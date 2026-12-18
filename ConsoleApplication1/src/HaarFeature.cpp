// TỔNG QUAN FILE HaarFeature.cpp: cài đặt đặc trưng Haar (xem giải thích đầy đủ ở HaarFeature.h).
// THỨ TỰ: constructor -> fromRegion -> các hàm thông tin (số ô, kích thước, hệ số) -> compute (tính giá trị)
//   -> danh sách ô trắng/đen (để vẽ) -> mô tả bằng chữ.
#include "HaarFeature.h"

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

HaarFeature::HaarFeature()
    : type(TWO_HORIZONTAL), x(0), y(0), w(1), h(1) {
}

HaarFeature::HaarFeature(HaarType type_, int x_, int y_, int w_, int h_)
    : type(type_), x(x_), y(y_), w(w_), h(h_) {
}

// fromRegion: tạo một feature loại `type` vừa khít một vùng chữ nhật (dùng khi người dùng KÉO CHUỘT chọn vùng
//   trong chế độ Haar Feature).
// CÁCH CHẠY: tạo một feature "mẫu" chỉ để hỏi số ô theo hai chiều (cellsAcross, cellsDown), rồi chia bề rộng và bề cao
//   vùng cho các số đó để ra kích thước MỘT ô (phần dư bị bỏ, ô tối thiểu 1 pixel). Góc feature đặt ở góc vùng.
HaarFeature HaarFeature::fromRegion(HaarType type, const Rect& region) {
    HaarFeature probe(type, 0, 0, 1, 1);          // chỉ để hỏi số ô theo hai chiều
    int cellW = region.w / probe.cellsAcross();
    int cellH = region.h / probe.cellsDown();
    if (cellW < 1) cellW = 1;
    if (cellH < 1) cellH = 1;
    return HaarFeature(type, region.x, region.y, cellW, cellH);
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

HaarType HaarFeature::getType() const { return type; }
int HaarFeature::getX() const { return x; }
int HaarFeature::getY() const { return y; }
int HaarFeature::getW() const { return w; }
int HaarFeature::getH() const { return h; }

// cellsAcross / cellsDown: số ô theo chiều ngang / dọc của lưới, phụ thuộc loại feature:
//   TWO_HORIZONTAL 2x1, TWO_VERTICAL 1x2, THREE_HORIZONTAL 3x1, THREE_VERTICAL 1x3, FOUR_RECT 2x2.
// Kích thước toàn feature = số ô * kích thước một ô (getTotalWidth / getTotalHeight).
int HaarFeature::cellsAcross() const {
    switch (type) {
        case TWO_HORIZONTAL:   return 2;
        case TWO_VERTICAL:     return 1;
        case THREE_HORIZONTAL: return 3;
        case THREE_VERTICAL:   return 1;
        case FOUR_RECT:        return 2;
    }
    return 1;
}

int HaarFeature::cellsDown() const {
    switch (type) {
        case TWO_HORIZONTAL:   return 1;
        case TWO_VERTICAL:     return 2;
        case THREE_HORIZONTAL: return 1;
        case THREE_VERTICAL:   return 3;
        case FOUR_RECT:        return 2;
    }
    return 1;
}

int HaarFeature::getTotalWidth() const { return cellsAcross() * w; }
int HaarFeature::getTotalHeight() const { return cellsDown() * h; }

// getBlackWeight: hệ số nhân của tổng vùng ĐEN: 2 cho feature 3 ô, 1 cho các loại còn lại (lý do ở phần tổng quan HaarFeature.h).
int HaarFeature::getBlackWeight() const {
    bool isThreeRect = (type == THREE_HORIZONTAL || type == THREE_VERTICAL);
    return isThreeRect ? 2 : 1;
}

// fitsInWindow: toàn bộ feature có nằm trong cửa sổ windowSize x windowSize không.
// Dùng khi NẠP model: một dòng trong model.txt có feature vượt ra ngoài cửa sổ nghĩa là file hỏng hoặc sai kích thước cửa sổ.
bool HaarFeature::fitsInWindow(int windowSize) const {
    return w > 0 && h > 0 && x >= 0 && y >= 0 &&
           x + getTotalWidth() <= windowSize &&
           y + getTotalHeight() <= windowSize;
}

// ------------------------------------------------------------
// Hàm hỗ trợ private
// ------------------------------------------------------------

// isWhiteCell: quy tắc BÀN CỜ - ô (i, j) là TRẮNG khi (i + j) chia hết cho 2, ngược lại là ĐEN.
// Là hàm static vì chỉ phụ thuộc i, j, không cần dữ liệu của feature nào.
//   2 ô ngang: (0,0) trắng, (1,0) đen.   3 ô ngang: trắng, đen, trắng.   4 ô: (0,0) trắng, (1,0) đen, (0,1) đen, (1,1) trắng.
bool HaarFeature::isWhiteCell(int i, int j) {
    return (i + j) % 2 == 0;
}

// cellRect: hình chữ nhật của ô (i, j) = (offsetX + x + i*w, offsetY + y + j*h, w, h).
// offset là vị trí cửa sổ trong ảnh lớn; (x, y) là vị trí feature trong cửa sổ; i*w, j*h dời sang ô thứ i, thứ j.
Rect HaarFeature::cellRect(int i, int j, int offsetX, int offsetY) const {
    return Rect(offsetX + x + i * w, offsetY + y + j * h, w, h);
}

// ------------------------------------------------------------
// Tính giá trị feature
//
//   giá trị = (tổng các ô trắng) - hệ số * (tổng các ô đen)
//
// Mỗi ô được tính bằng IntegralImage::sumRect (4 phép tra bảng).
// ------------------------------------------------------------
// compute: TÍNH GIÁ TRỊ của feature trên một cửa sổ. Đây là hàm được gọi hàng triệu lần khi huấn luyện và nhận diện.
// CÁCH CHẠY:
//   white = 0, black = 0
//   với mỗi ô (i, j) của lưới: s = ii.sumRect(ô đó)   (4 phép tra bảng)
//        nếu ô trắng: white += s, ngược lại black += s
//   trả về  white - hệ số * black
// VÍ DỤ trên ảnh 4x4 (1..16), TWO_HORIZONTAL ô 2x2 tại (0, 0): ô trắng (trái) = 1+2+5+6 = 14, ô đen (phải) = 3+4+7+8 = 22,
//   giá trị = 14 - 22 = -8.
// VÌ SAO trả về số nguyên (long long): chưa chuẩn hóa; việc chia cho sigma làm ở WeakClassifier để tách rõ trách nhiệm.
// VÌ SAO chỉ MỘT vòng lặp cho cả 5 loại: nhờ quy tắc bàn cờ, không cần viết 5 hàm riêng (ít lỗi, dễ giải thích).
long long HaarFeature::compute(const IntegralImage& ii, int offsetX, int offsetY) const {
    long long whiteSum = 0;
    long long blackSum = 0;

    for (int j = 0; j < cellsDown(); j++) {
        for (int i = 0; i < cellsAcross(); i++) {
            long long cellSum = ii.sumRect(cellRect(i, j, offsetX, offsetY));
            if (isWhiteCell(i, j)) {
                whiteSum += cellSum;
            } else {
                blackSum += cellSum;
            }
        }
    }
    return whiteSum - getBlackWeight() * blackSum;
}

// ------------------------------------------------------------
// Danh sách các hình chữ nhật trắng / đen (để vẽ và để demo)
// ------------------------------------------------------------

// getWhiteRects / getBlackRects: danh sách các hình chữ nhật trắng / đen của feature (đã dời theo offset).
// Dùng để VẼ (ô trắng tô xanh lá, ô đen tô đỏ) và để tính tổng từng vùng khi trình diễn. Dùng cùng quy tắc isWhiteCell với
// compute nên hình vẽ và giá trị tính không thể mâu thuẫn nhau.
std::vector<Rect> HaarFeature::getWhiteRects(int offsetX, int offsetY) const {
    std::vector<Rect> result;
    for (int j = 0; j < cellsDown(); j++) {
        for (int i = 0; i < cellsAcross(); i++) {
            if (isWhiteCell(i, j)) {
                result.push_back(cellRect(i, j, offsetX, offsetY));
            }
        }
    }
    return result;
}

std::vector<Rect> HaarFeature::getBlackRects(int offsetX, int offsetY) const {
    std::vector<Rect> result;
    for (int j = 0; j < cellsDown(); j++) {
        for (int i = 0; i < cellsAcross(); i++) {
            if (!isWhiteCell(i, j)) {
                result.push_back(cellRect(i, j, offsetX, offsetY));
            }
        }
    }
    return result;
}

std::string HaarFeature::getTypeName() const {
    switch (type) {
        case TWO_HORIZONTAL:   return "TWO_HORIZONTAL";
        case TWO_VERTICAL:     return "TWO_VERTICAL";
        case THREE_HORIZONTAL: return "THREE_HORIZONTAL";
        case THREE_VERTICAL:   return "THREE_VERTICAL";
        case FOUR_RECT:        return "FOUR_RECT";
    }
    return "UNKNOWN";
}

// describe: một dòng chữ mô tả feature (loại, vị trí, kích thước ô, kích thước tổng), ví dụ
//   "TWO_HORIZONTAL x=0 y=0 cell=4x4 total=8x4". Dùng khi in ra màn hình và trong Demo Mode.
std::string HaarFeature::describe() const {
    return getTypeName() + " x=" + std::to_string(x) + " y=" + std::to_string(y) +
           " cell=" + std::to_string(w) + "x" + std::to_string(h) +
           " total=" + std::to_string(getTotalWidth()) + "x" + std::to_string(getTotalHeight());
}
