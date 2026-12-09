/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_MPI_H_
#define GEMPIC_MPI_H_

#include <atomic>
#include <chrono>
#include <iostream>
#include <mpi.h>
#include <string>
#include <thread>

#include "GEMPIC_Parameters.H"

namespace Gempic::Utils
{
namespace Impl
{
void get_input_with_timeout (int timeoutSeconds)
{
    std::atomic<bool> inputReceived{false};

    std::cout << "MPI debug mode on\n";
    std::cout << "Please attach to process, then enter a number and hit ENTER\n";

    std::thread(
        [&] ()
        {
            int remaining = timeoutSeconds;
            std::string clearline(31, ' ');
            while (remaining > 0 && !inputReceived)
            {
                std::cout << clearline << "\rYou have " << remaining << " seconds remaining\r"
                          << std::flush;
                std::this_thread::sleep_for(std::chrono::seconds(1));
                --remaining;
            }

            if (!inputReceived)
            {
                std::terminate();
            }
        })
        .detach();

    std::string dummy;
    std::getline(std::cin, dummy);
    inputReceived = true;
}

enum class MpiDebugMode : bool
{
    False = false, // disable mpi debugging mode
    True = true,   // enable mpi debugging mode
};

template <MpiDebugMode userMpiMode>
void set_mpi_debugging(int& myrank, int& nMPIranks);

template <>
void set_mpi_debugging<MpiDebugMode::True>(int& myrank, int& nMPIranks)
{
#ifdef AMREX_USE_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &nMPIranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    if (myrank == 0)
    {
        get_input_with_timeout(30);
    }

    MPI_Barrier(MPI_COMM_WORLD); // All threads will wait here until you give thread 0 an input
#endif
}
template <>

void set_mpi_debugging<MpiDebugMode::False>(int& myrank, int& nMPIranks)
{
    myrank = 0;
    nMPIranks = 1;
#ifdef AMREX_USE_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &nMPIranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
#endif
}
} // namespace Impl

/**
 * @brief If the runtime input parameter 'Debugging.mpiDebuggingMode' has been set to 1,
 *        pauses execution for 30s to let the user attach a debugger to a process.
 *
 * @param myrank    filled with the rank number. 0 if MPI is not enabled.
 * @param nMPIrank  filled with the number of MPI ranks. 1 if MPI is not enabled.
 */
void mpi_debugging (int& myrank, int& nMPIranks)
{
    using namespace Impl;
    int userMpiMode{0}; // default false
    Gempic::Io::Parameters parameters{};
    Gempic::Io::Parameters params("Debugging");
    params.get_or_set("mpiDebuggingMode", userMpiMode);
    if (static_cast<bool>(userMpiMode))
    {
        set_mpi_debugging<MpiDebugMode::True>(myrank, nMPIranks);
    }
    else
    {
        set_mpi_debugging<MpiDebugMode::False>(myrank, nMPIranks);
    }
}
} // namespace Gempic::Utils
#endif
