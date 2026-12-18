#include "RectUtils.h"

#include <algorithm>

// intersectionArea: diện tích phần chung của hai hình chữ nhật.
// CÁCH CHẠY: lấy cạnh trái lớn hơn, cạnh trên lớn hơn, cạnh phải nhỏ hơn, cạnh dưới nhỏ hơn. Nếu phần chung
//   có bề rộng hoặc bề cao <= 0 thì hai hình rời nhau (trả 0); ngược lại trả (phải - trái) * (dưới - trên).
int intersectionArea(const Rect& a, const Rect& b) {
    int left = std::max(a.x, b.x);
    int top = std::max(a.y, b.y);
    int right = std::min(a.x + a.w, b.x + b.w);
    int bottom = std::min(a.y + a.h, b.y + b.h);
    if (right <= left || bottom <= top) {
        return 0;
    }
    return (right - left) * (bottom - top);
}

// overlapRatio = IoU (Intersection over Union) = diện tích giao / diện tích hợp, nằm trong [0, 1].
// CÁCH CHẠY: hợp = diện tích a + diện tích b - giao (trừ giao vì phần chung bị cộng hai lần).
// VÌ SAO DÙNG IoU: đo "hai khung giống nhau cỡ nào" mà không phụ thuộc kích thước khung. Dùng khi GỘP khung
//   chồng nhau trong FaceDetector (IoU > 0,3 thì coi là cùng một khuôn mặt).
// BIÊN: nếu hợp <= 0 (khung rỗng) trả 0 để không chia cho 0.
double overlapRatio(const Rect& a, const Rect& b) {
    int inter = intersectionArea(a, b);
    int unionArea = a.w * a.h + b.w * b.h - inter;
    if (unionArea <= 0) {
        return 0.0;
    }
    return static_cast<double>(inter) / unionArea;
}
