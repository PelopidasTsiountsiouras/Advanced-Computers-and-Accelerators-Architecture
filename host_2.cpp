#include "xcl2.hpp"
#include "event_timer.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

static bool is_valid_dim(int dim) {
    if (dim < 2 || dim > 512) {
        return false;
    }
    return (dim & (dim - 1)) == 0;
}

static void compute_sw_reference(const std::vector<int, aligned_allocator<int>> &A,
                                 std::vector<int, aligned_allocator<int>> &C_ref,
                                 int height,
                                 int width) {
    for (int i = 0; i < height; i++) {
        int row_min = 255;
        int row_max = 0;

        for (int j = 0; j < width; j++) {
            int val = A[i * width + j];
            if (val > row_max) {
                row_max = val;
            }
            if (val < row_min) {
                row_min = val;
            }
        }

        unsigned int R = (unsigned int)(row_max - row_min);
        unsigned int S = 0;
        if (R > 0) {
            S = (255u << 16) / R;
        }

        for (int j = 0; j < width; j++) {
            int val = A[i * width + j];
            if (R == 0) {
                C_ref[i * width + j] = val;
            } else {
                C_ref[i * width + j] = (((val - row_min) * (int)S) + (1 << 15)) >> 16;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 4) {
        std::cout << "Usage: " << argv[0] << " <XCLBIN File> [height width]" << std::endl;
        return EXIT_FAILURE;
    }

    std::string binaryFile;
    std::vector<int> dim_args;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg.size() >= 7 && arg.rfind(".xclbin") == arg.size() - 7) {
            binaryFile = arg;
        } else {
            dim_args.push_back(std::atoi(argv[i]));
        }
    }

    if (binaryFile.empty()) {
        std::cout << "Error: Could not find .xclbin argument." << std::endl;
        std::cout << "Usage: " << argv[0] << " <XCLBIN File> [height width]" << std::endl;
        return EXIT_FAILURE;
    }

    int height = 64;
    int width = 64;
    if (dim_args.size() >= 2) {
        height = dim_args[0];
        width = dim_args[1];
    } else if (dim_args.size() == 1) {
        std::cout << "Error: Please provide both height and width." << std::endl;
        return EXIT_FAILURE;
    }

    if (argc == 4) {
        height = std::atoi(argv[2]);
        width = std::atoi(argv[3]);
    }

    if (!is_valid_dim(height) || !is_valid_dim(width)) {
        std::cout << "Error: height and width must be powers of 2 in [2, 512]." << std::endl;
        return EXIT_FAILURE;
    }

    const int num_pixels = height * width;
    EventTimer et;

    size_t image_size_bytes = sizeof(int) * static_cast<size_t>(num_pixels);
    cl_int err;
    cl::Context context;
    cl::Kernel krnl_contrast_stretch;
    cl::CommandQueue q;

    // Allocate aligned host memory
    et.add("Allocate Memory in Host Memory");
    std::vector<int, aligned_allocator<int>> source_A(num_pixels);
    std::vector<int, aligned_allocator<int>> source_hw_results(num_pixels, 0);
    std::vector<int, aligned_allocator<int>> source_sw_results(num_pixels, 0);
    et.finish();

    // Initialize A: rows with varying ranges + at least one constant row (R == 0)
    et.add("Fill the buffers");
    std::srand(42);
    int const_row = height / 2;
    for (int i = 0; i < height; i++) {
        if (i == const_row) {
            for (int j = 0; j < width; j++) {
                source_A[i * width + j] = 120;
            }
        } else {
            int low = (i * 13) % 100;
            int high = std::min(255, low + 40 + ((i * 29) % 160));
            int span = std::max(1, high - low + 1);
            for (int j = 0; j < width; j++) {
                source_A[i * width + j] = low + (std::rand() % span);
            }
        }
    }
    compute_sw_reference(source_A, source_sw_results, height, width);
    et.finish();

    // OPENCL HOST CODE AREA START
    et.add("Load Binary File to Alveo U200");
    auto devices = xcl::get_xil_devices();
    auto fileBuf = xcl::read_binary_file(binaryFile);
    cl::Program::Binaries bins{{fileBuf.data(), fileBuf.size()}};
    int valid_device = 0;
    for (unsigned int i = 0; i < devices.size(); i++) {
        auto device = devices[i];
        OCL_CHECK(err, context = cl::Context(device, nullptr, nullptr, nullptr, &err));
        OCL_CHECK(err, q = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err));

        std::cout << "Trying to program device[" << i << "]: " << device.getInfo<CL_DEVICE_NAME>() << std::endl;
        cl::Program program(context, {device}, bins, nullptr, &err);
        if (err != CL_SUCCESS) {
            std::cout << "Failed to program device[" << i << "] with xclbin file!\n";
        } else {
            std::cout << "Device[" << i << "]: program successful!\n";
            OCL_CHECK(err, krnl_contrast_stretch = cl::Kernel(program, "vadd", &err));
            valid_device++;
            break;
        }
    }
    if (valid_device == 0) {
        std::cout << "Failed to program any device found, exit!\n";
        exit(EXIT_FAILURE);
    }
    et.finish();

    // Allocate global memory buffers
    et.add("Allocate Buffer in Global Memory");
    OCL_CHECK(err, cl::Buffer buffer_A(context,
                                        CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,
                                        image_size_bytes,
                                        source_A.data(),
                                        &err));
    OCL_CHECK(err, cl::Buffer buffer_C(context,
                                        CL_MEM_USE_HOST_PTR | CL_MEM_WRITE_ONLY,
                                        image_size_bytes,
                                        source_hw_results.data(),
                                        &err));
    et.finish();

    // Set kernel arguments (A, C, height, width)
    et.add("Set the Kernel Arguments");
    OCL_CHECK(err, err = krnl_contrast_stretch.setArg(0, buffer_A));
    OCL_CHECK(err, err = krnl_contrast_stretch.setArg(1, buffer_C));
    OCL_CHECK(err, err = krnl_contrast_stretch.setArg(2, height));
    OCL_CHECK(err, err = krnl_contrast_stretch.setArg(3, width));
    et.finish();

    // Copy input data from host to device global memory
    et.add("Copy input data to device global memory");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_A}, 0));
    et.finish();

    // Launch the kernel
    et.add("Launch the Kernel");
    OCL_CHECK(err, err = q.enqueueTask(krnl_contrast_stretch));
    et.finish();

    // Copy output data back from device global memory to host memory
    et.add("Copy Result from Device Global Memory to Host Local Memory");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_C}, CL_MIGRATE_MEM_OBJECT_HOST));
    OCL_CHECK(err, err = q.finish());
    et.finish();
    // OPENCL HOST CODE AREA END

    // Verify hardware output against software reference
    et.add("Compare the results of the Device to the simulation");
    bool match = true;
    int mismatch_count = 0;
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int idx = i * width + j;
            if (source_hw_results[idx] != source_sw_results[idx]) {
                std::cout << "Error: Result mismatch at row=" << i << ", col=" << j
                          << " (idx=" << idx << ") | SW result = " << source_sw_results[idx]
                          << ", HW result = " << source_hw_results[idx] << std::endl;
                match = false;
                mismatch_count++;
                if (mismatch_count >= 20) {
                    break;
                }
            }
        }
        if (mismatch_count >= 20) {
            break;
        }
    }
    et.finish();

    std::cout << "Image dimensions: " << height << " x " << width << " (" << num_pixels << " pixels)" << std::endl;
    std::cout << "--------------- Key execution times ---------------" << std::endl;
    et.print();

    std::cout << "TEST " << (match ? "PASSED" : "FAILED") << std::endl;
    return (match ? EXIT_SUCCESS : EXIT_FAILURE);
}