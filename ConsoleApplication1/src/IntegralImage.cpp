// TỔNG QUAN FILE IntegralImage.cpp: cài đặt bảng tích lũy (xem ý tưởng tổng quát ở IntegralImage.h).
// ĐỊNH NGHĨA: S(x, y) = tổng mọi pixel nằm ở các cột 0..x-1 và các hàng 0..y-1 (hàng/cột 0 của bảng luôn là 0).
// VÍ DỤ ảnh 4x4 gồm 1..16 theo từng hàng cho bảng 5x5:
//         0   0   0   0   0
//         0   1   3   6  10
//         0   6  14  24  36
//         0  15  33  54  78
//         0  28  60  96 136
//   Vùng 2x2 bắt đầu ở (1, 1) gồm các pixel 6, 7, 10, 11: A = S(1,1) = 1, B = S(3,1) = 6, C = S(1,3) = 15,
//   D = S(3,3) = 54  =>  D - B - C + A = 54 - 6 - 15 + 1 = 34 = 6 + 7 + 10 + 11.
#include "IntegralImage.h"

#include <cmath>

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

// Constructor mặc định: bảng RỖNG (isEmpty() = true). stride = 1 vì (0 + 1). Dùng khi cần khai báo trước, nạp ảnh sau bằng build().
IntegralImage::IntegralImage()
    : width(0), height(0), stride(1), sum(), squareSum() {
}

IntegralImage::IntegralImage(const Image& image)
    : width(0), height(0), stride(1), sum(), squareSum() {
    build(image);
}

// ------------------------------------------------------------
// Tạo bảng tích lũy
// ------------------------------------------------------------

// build: tạo (hoặc tạo lại) bảng từ một ảnh bất kỳ.
// CÁCH CHẠY: ảnh rỗng thì xóa bảng. Ảnh xám thì dùng luôn; ảnh MÀU thì đổi sang xám bằng toGrayscale() trước
//   (Integral Image luôn tính trên ảnh xám). Việc lập bảng nằm ở buildFromGray.
// VÌ SAO nhận cả ảnh màu: để người dùng class không phải nhớ đổi xám trước, tránh nhầm lẫn.
void IntegralImage::build(const Image& image) {
    if (image.isEmpty()) {
        width = 0;
        height = 0;
        stride = 1;
        sum.clear();
        squareSum.clear();
        return;
    }

    if (image.getChannels() == 1) {
        buildFromGray(image);
    } else {
        buildFromGray(image.toGrayscale());
    }
}

// Công thức xây bảng (đi từ trên xuống, từ trái sang phải):
//
//   S(x+1, y+1) = (tổng pixel hàng y, từ cột 0 đến cột x)   <- "rowSum"
//               + S(x+1, y)                                  <- tổng của các hàng phía trên
//
// Hàng 0 và cột 0 của bảng giữ nguyên giá trị 0.
// buildFromGray: LẬP BẢNG bằng MỘT lượt quét ảnh (độ phức tạp O(W * H)).
// CÁCH CHẠY, với mỗi hàng y từ trên xuống, mỗi cột x từ trái sang:
//   1) rowSum += pixel(x, y)           (tổng các pixel của hàng y đến cột x - cộng dồn khi đi ngang)
//   2) S(x+1, y+1) = rowSum + S(x+1, y)  (cộng thêm ô NGAY PHÍA TRÊN, vốn đã chứa tổng của mọi hàng trên)
//   Làm giống hệt cho bảng bình phương (cộng pixel * pixel).
// VÌ SAO công thức đúng: S(x+1, y+1) là tổng của "các hàng trước" (chính là S(x+1, y)) cộng với phần của hàng y.
// VÍ DỤ ảnh 1..16: hàng 0 cho 1, 3, 6, 10; hàng 1 có rowSum 5, 11, 18, 26 cộng ô phía trên (1, 3, 6, 10) ra 6, 14, 24, 36.
void IntegralImage::buildFromGray(const Image& gray) {
    width = gray.getWidth();
    height = gray.getHeight();
    stride = width + 1;

    size_t tableSize = static_cast<size_t>(stride) * (height + 1);
    sum.assign(tableSize, 0);
    squareSum.assign(tableSize, 0);

    for (int y = 0; y < height; y++) {
        long long rowSum = 0;          // cộng dồn pixel của hàng y
        long long rowSquareSum = 0;    // cộng dồn pixel^2 của hàng y

        for (int x = 0; x < width; x++) {
            long long p = gray.getPixel(x, y);
            rowSum += p;
            rowSquareSum += p * p;

            int here  = (y + 1) * stride + (x + 1);   // ô S(x+1, y+1)
            int above = y * stride + (x + 1);         // ô S(x+1, y)
            sum[here] = rowSum + sum[above];
            squareSum[here] = rowSquareSum + squareSum[above];
        }
    }
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

bool IntegralImage::isEmpty() const { return sum.empty(); }
int IntegralImage::getWidth() const { return width; }
int IntegralImage::getHeight() const { return height; }

// getValue(x, y): đọc ô S(x, y) của bảng; x thuộc [0, width], y thuộc [0, height]. Ngoài khoảng thì trả 0.
// Chủ yếu dùng để HIỂN THỊ các giá trị A, B, C, D khi trình diễn (Demo Mode, màn hình nhập tay ở bài test).
long long IntegralImage::getValue(int x, int y) const {
    if (x < 0 || x > width || y < 0 || y > height || isEmpty()) {
        return 0;
    }
    return sum[y * stride + x];
}

// ------------------------------------------------------------
// Tổng vùng bằng 4 phép tra bảng:  D - B - C + A
// ------------------------------------------------------------

// isValidRect: hình chữ nhật có nằm TRỌN trong ảnh không (w, h > 0, 0 <= x, x + w <= width, tương tự cho y).
// VÌ SAO kiểm tra: sumRect sẽ tra bảng ở các góc; nếu hình vượt ngoài ảnh thì chỉ số vượt mảng. Trả 0 an toàn hơn.
bool IntegralImage::isValidRect(const Rect& r) const {
    return !isEmpty() && r.w > 0 && r.h > 0 &&
           r.x >= 0 && r.y >= 0 &&
           r.x + r.w <= width && r.y + r.h <= height;
}

// rectSum: HÀM LÕI - tổng giá trị trong một hình chữ nhật của MỘT bảng (bảng tổng hoặc bảng bình phương).
// CÁCH CHẠY: lấy 4 GÓC của hình (không phải 4 pixel):
//      A = S(x    , y    )  góc trên-trái        B = S(x + w, y    )  góc trên-phải
//      C = S(x    , y + h)  góc dưới-trái        D = S(x + w, y + h)  góc dưới-phải
//   rồi trả D - B - C + A.
// VÌ SAO ĐÚNG: D là tổng cả vùng từ gốc đến góc dưới-phải; trừ B (phần phía trên hình) và trừ C (phần bên trái hình);
//   phần góc trên-trái bị trừ HAI lần nên cộng A lại một lần. Còn lại đúng vùng cần tính.
// VÌ SAO nhận bảng làm tham số: dùng chung một công thức cho cả bảng tổng và bảng tổng bình phương.
long long IntegralImage::rectSum(const std::vector<long long>& table, const Rect& r) const {
    if (!isValidRect(r)) {
        return 0;
    }
    long long A = table[r.y * stride + r.x];                 // góc trên-trái
    long long B = table[r.y * stride + (r.x + r.w)];         // góc trên-phải
    long long C = table[(r.y + r.h) * stride + r.x];         // góc dưới-trái
    long long D = table[(r.y + r.h) * stride + (r.x + r.w)]; // góc dưới-phải
    return D - B - C + A;
}

// sumRect: tổng pixel của hình chữ nhật r = rectSum trên bảng tổng. ĐÂY LÀ HÀM ĐƯỢC GỌI NHIỀU NHẤT trong cả chương trình
//   (mỗi ô của mỗi Haar feature gọi một lần). Luôn tốn 4 phép tra bảng dù hình to hay nhỏ.
long long IntegralImage::sumRect(const Rect& r) const {
    return rectSum(sum, r);
}

long long IntegralImage::sumSquareRect(const Rect& r) const {
    return rectSum(squareSum, r);
}

// ------------------------------------------------------------
// Trung bình và độ lệch chuẩn của một cửa sổ
//
//   mean     = (tổng pixel) / (số pixel)
//   variance = (tổng pixel^2) / (số pixel) - mean^2
//   stddev   = sqrt(variance)
// ------------------------------------------------------------

// windowMean: giá trị pixel trung bình của vùng = tổng / số pixel (w * h). Vùng không hợp lệ thì trả 0.
double IntegralImage::windowMean(const Rect& r) const {
    if (!isValidRect(r)) {
        return 0.0;
    }
    double area = static_cast<double>(r.w) * r.h;
    return sumRect(r) / area;
}

// windowStdDev: độ lệch chuẩn sigma của các pixel trong vùng, tính chỉ bằng vài phép tra bảng.
// CÔNG THỨC: variance = (tổng pixel^2) / n - mean^2;  sigma = căn bậc hai của variance.
// CÁCH CHẠY: lấy tổng và tổng bình phương của vùng từ hai bảng, tính mean và variance. Nếu variance âm một chút
//   vì sai số làm tròn số thực thì đặt bằng 0 để căn bậc hai không lỗi.
// VÌ SAO cần sigma: (1) chuẩn hóa giá trị Haar feature để không phụ thuộc độ sáng/tương phản;
//   (2) cửa sổ có sigma quá nhỏ là vùng phẳng (tường, trời), không thể là khuôn mặt nên loại ngay.
double IntegralImage::windowStdDev(const Rect& r) const {
    if (!isValidRect(r)) {
        return 0.0;
    }
    double area = static_cast<double>(r.w) * r.h;
    double mean = sumRect(r) / area;
    double variance = sumSquareRect(r) / area - mean * mean;
    if (variance < 0.0) {
        variance = 0.0;              // tránh sai số làm tròn ra số âm
    }
    return std::sqrt(variance);
}

// ------------------------------------------------------------
// Ảnh để quan sát bảng tích lũy
// Ô S(x+1, y+1) tương ứng pixel (x, y) của ảnh gốc.
// Ô lớn nhất là góc dưới-phải = tổng toàn bộ ảnh -> map thành 255.
// ------------------------------------------------------------

// toVisualImage: biến bảng thành một ảnh xám 8 bit để NHÌN (không dùng trong thuật toán).
// CÁCH CHẠY: lấy giá trị lớn nhất (ô góc dưới-phải = tổng toàn ảnh), rồi với mỗi pixel đặt v * 255 / max.
// Ảnh kết quả sáng dần từ góc trên-trái xuống góc dưới-phải, vì mỗi ô là tổng CỘNG DỒN chứ không phải bản sao ảnh gốc.
// Dùng cho nút Integral và bước 3 của Demo Mode.
Image IntegralImage::toVisualImage() const {
    if (isEmpty()) {
        return Image();
    }

    Image visual(width, height, 1);
    long long maxValue = sum[height * stride + width];
    if (maxValue == 0) {
        return visual;               // ảnh toàn đen
    }

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            long long v = sum[(y + 1) * stride + (x + 1)];
            visual.setPixel(x, y, 0, static_cast<unsigned char>(v * 255 / maxValue));
        }
    }
    return visual;
}
