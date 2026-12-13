#include <linalg/QRFactorisation.hpp>
#include <stdexcept>

namespace linalg {
	QRFactorisation Matrix::qrFactorisation() const {
		if ((*this).rows() < (*this).cols()) {
			throw std::invalid_argument("Reduced QR factorisation requires at least as many rows as columns.");
		}

		Matrix Q((*this).rows(), (*this).cols());
		Matrix R((*this).cols(), (*this).cols());

		return { Q, R };
	}
}