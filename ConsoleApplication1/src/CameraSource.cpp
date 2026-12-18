#include "CameraSource.h"

CameraSource::CameraSource() : capture() {
}

CameraSource::~CameraSource() {
    close();
}

// open: mở webcam số `index` (0 = webcam mặc định). Đóng cái đang mở trước. Trên Windows thử backend DirectShow (CAP_DSHOW) trước vì thường mở nhanh
// hơn, nếu thất bại thì dùng backend mặc định. Trả false nếu không mở được (webcam bận, không có, thiếu quyền).
bool CameraSource::open(int index) {
    close();
#ifdef _WIN32
    // Trên Windows, DirectShow thường mở webcam nhanh hơn backend mặc định.
    if (capture.open(index, cv::CAP_DSHOW) && capture.isOpened()) {
        return true;
    }
    capture.release();
#endif
    return capture.open(index) && capture.isOpened();
}

void CameraSource::close() {
    if (capture.isOpened()) {
        capture.release();
    }
}

bool CameraSource::isOpened() const {
    return capture.isOpened();
}

// read: đọc MỘT khung hình. CÁCH CHẠY: chưa mở thì false; capture.read ra cv::Mat; rỗng thì false; đổi sang Image bằng fromMat (đảo B <-> R).
// Khi thất bại `frame` được GIỮ NGUYÊN (không bị ghi đè bằng ảnh rỗng), nên GUI vẫn còn khung hình cuối để hiển thị.
bool CameraSource::read(Image& frame) {
    if (!capture.isOpened()) {
        return false;
    }
    cv::Mat mat;
    if (!capture.read(mat) || mat.empty()) {
        return false;
    }
    Image converted = Image::fromMat(mat);
    if (converted.isEmpty()) {
        return false;
    }
    frame = converted;
    return true;
}
