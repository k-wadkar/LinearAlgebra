// For testing, use the x64 Developer Command Prompt with working directory LinearAlgebra

// Run: 
// cmake --build out/build/x64-debug --target example
// out\build\x64-debug\example.exe

#include <iostream>
#include <linalg/Matrix.hpp>
#include <linalg/QRFactorisation.hpp>
#include <stdexcept>
#include <iomanip>

int main()
{   
    /*linalg::PermutationMatrix A(6);

    A.swapRows(0, 3);

    A.swapRows(3, 2);

    A.swapRows(0, 5);

    A.swapRows(1, 4);

    std::cout << A;*/

    linalg::Matrix X(4, 4);

    X(0, 1) = 3;
    X(0, 2) = 1;

    X(1, 0) = 2;
    X(1, 1) = 1;
    X(1, 3) = 1;

    X(2, 3) = 5;

    X(3, 2) = 4;
    X(3, 3) = 2;
    
    linalg::QRFactorisation F = X.qrFactorisation();

    std::cout << X << "\n\n";
    std::cout << F.Q << "\n\n";
    std::cout << F.R << "\n\n";

    return 0;
}

