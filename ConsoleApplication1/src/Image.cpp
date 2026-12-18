// TỔNG QUAN FILE Image.cpp: cài đặt các hàm của class Image (xem giải thích chi tiết ở Image.h).
// THỨ TỰ TRONG FILE: constructor -> truy cập pixel -> biến đổi ảnh (xám, cắt, resize, lật) -> hàm vẽ
//   (tô màu, dán ảnh) -> đọc/ghi file -> cầu nối với cv::Mat.
#include "Image.h"

#include <algorithm>

#include <opencv2/imgcodecs.hpp>   // cv::imread, cv::imwrite
#include <opencv2/imgproc.hpp>     // cv::resize

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

// Ảnh rỗng: chưa có pixel nào.
// Constructor mặc định: tạo ảnh RỖNG (0 x 0, không có pixel). isEmpty() trả true.
// VÌ SAO cần "ảnh rỗng": dùng làm giá trị "không có ảnh" và làm kết quả báo lỗi (ví dụ crop vượt biên,
//   đọc file thất bại) mà không cần ném ngoại lệ - đơn giản hơn cho mức OOP cơ bản.
Image::Image() : width(0), height(0), channels(0), data() {
}

// Tạo ảnh w x h, ch kênh, mọi byte đều bằng fillValue.
// Nếu tham số sai (kích thước <= 0, ch khác 1 và 3) thì tạo ảnh rỗng.
// Constructor tạo ảnh w x h, ch kênh, mọi byte bằng fillValue.
// CÁCH CHẠY: kiểm tra tham số (kích thước > 0 và ch là 1 hoặc 3). Hợp lệ thì gán width/height/channels rồi
//   data.assign(w * h * ch, fillValue) cấp phát và tô mọi byte. Không hợp lệ thì để nguyên ảnh rỗng.
// VÌ SAO static_cast<size_t>: ép về kiểu số lớn trước khi nhân để ảnh lớn không bị tràn số int.
Image::Image(int w, int h, int ch, unsigned char fillValue)
    : width(0), height(0), channels(0), data() {
    bool valid = (w > 0 && h > 0 && (ch == 1 || ch == 3));
    if (valid) {
        width = w;
        height = h;
        channels = ch;
        data.assign(static_cast<size_t>(w) * h * ch, fillValue);
    }
}

// ------------------------------------------------------------
// Hàm hỗ trợ private
// ------------------------------------------------------------

// indexOf: chỉ số trong mảng 1 chiều của pixel (x, y), kênh c. Công thức và ví dụ xem ở Image.h.
// VÌ SAO lưu mảng 1 chiều (hàng nối tiếp hàng) thay vì vector<vector<>>: gọn, nhanh, các pixel liền nhau
//   trong bộ nhớ, và dễ copy cả ảnh bằng một lệnh.
int Image::indexOf(int x, int y, int c) const {
    return (y * width + x) * channels + c;
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

int Image::getWidth() const { return width; }
int Image::getHeight() const { return height; }
int Image::getChannels() const { return channels; }
bool Image::isEmpty() const { return data.empty(); }

// isInside: (x, y) có nằm trong ảnh không. Dùng để kiểm tra biên trước mọi lần đọc/ghi pixel.
bool Image::isInside(int x, int y) const {
    return x >= 0 && x < width && y >= 0 && y < height;
}

// ------------------------------------------------------------
// Truy cập pixel
// ------------------------------------------------------------

// Ngoài ảnh hoặc kênh sai thì trả về 0 (không làm chương trình sập).
// getPixel / setPixel: đọc / ghi một byte của pixel (x, y), kênh c, CÓ KIỂM TRA BIÊN.
// CÁCH CHẠY: nếu (x, y) ngoài ảnh hoặc kênh sai thì getPixel trả 0 (setPixel bỏ qua), nếu không thì
//   truy cập data[indexOf(x, y, c)].
// VÌ SAO kiểm tra thay vì tin tưởng người gọi: cửa sổ trượt, vẽ giao diện... rất dễ chạm mép ảnh; trả 0
//   giúp chương trình không bao giờ truy cập ngoài mảng (lỗi bộ nhớ). Đổi lại mỗi lần gọi tốn thêm vài phép so sánh,
//   nên các vòng lặp nặng (Integral Image) vẫn dùng getPixel nhưng chỉ chạy một lần mỗi ảnh.
unsigned char Image::getPixel(int x, int y, int c) const {
    if (!isInside(x, y) || c < 0 || c >= channels) {
        return 0;
    }
    return data[indexOf(x, y, c)];
}

void Image::setPixel(int x, int y, int c, unsigned char value) {
    if (!isInside(x, y) || c < 0 || c >= channels) {
        return;
    }
    data[indexOf(x, y, c)] = value;
}

// ------------------------------------------------------------
// Chuyển ảnh màu sang ảnh xám (TỰ CÀI ĐẶT)
//
//   gray = 0.299 * R + 0.587 * G + 0.114 * B
//
// Để tránh số thực, ta nhân cả công thức với 1000 rồi chia lại,
// cộng thêm 500 để làm tròn thay vì cắt bỏ phần thập phân.
// ------------------------------------------------------------
// toGrayscale: chuyển ảnh màu sang ảnh xám (TỰ CÀI ĐẶT, đây là một bước của pipeline Viola-Jones).
// CÁCH CHẠY: ảnh rỗng thì trả ảnh rỗng; ảnh đã xám thì trả bản sao. Ngược lại với MỖI pixel:
//   đọc R, G, B rồi tính gray = (299*R + 587*G + 114*B + 500) / 1000 và ghi vào ảnh mới 1 kênh.
// VÌ SAO công thức 0,299 / 0,587 / 0,114: mắt người nhạy nhất với xanh lá, rồi đỏ, ít nhất với xanh dương.
// VÌ SAO số nguyên (nhân 1000 rồi chia): tránh số thực, nhanh và cho kết quả giống nhau trên mọi máy.
//   Cộng 500 trước khi chia để LÀM TRÒN thay vì cắt bỏ phần thập phân. Đã kiểm chứng khớp cv::cvtColor (lệch tối đa 1 mức).
// VÌ SAO cần ảnh xám: đặc trưng Haar chỉ so sánh vùng sáng với vùng tối, không cần màu; dữ liệu giảm 3 lần.
// CHÚ Ý C++: gray.data là thành viên private của một đối tượng Image KHÁC, nhưng vẫn truy cập được vì
//   private bảo vệ theo CLASS chứ không theo từng đối tượng.
Image Image::toGrayscale() const {
    if (isEmpty()) {
        return Image();
    }
    if (channels == 1) {
        return *this;               // đã là ảnh xám: trả về bản sao
    }

    Image gray(width, height, 1);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int r = data[indexOf(x, y, 0)];
            int g = data[indexOf(x, y, 1)];
            int b = data[indexOf(x, y, 2)];
            int value = (299 * r + 587 * g + 114 * b + 500) / 1000;
            gray.data[y * width + x] = static_cast<unsigned char>(value);
        }
    }
    return gray;
}

// ------------------------------------------------------------
// Cắt một vùng chữ nhật. Vùng phải nằm TRỌN trong ảnh,
// nếu không trả về ảnh rỗng.
// ------------------------------------------------------------
// crop: cắt một vùng chữ nhật ra thành ảnh mới.
// CÁCH CHẠY: kiểm tra vùng nằm TRỌN trong ảnh (x, y >= 0 và x + w, y + h <= kích thước ảnh, w, h > 0); nếu sai trả
//   ảnh rỗng. Hợp lệ thì tạo ảnh r.w x r.h và chép từng pixel từ (r.x + x, r.y + y).
// VÌ SAO không tự cắt bớt phần vượt biên: im lặng "sửa" tham số sẽ che giấu lỗi của người gọi; trả ảnh rỗng
//   để người gọi phát hiện ra ngay (isEmpty()).
Image Image::crop(const Rect& r) const {
    bool valid = !isEmpty() && r.w > 0 && r.h > 0 &&
                 r.x >= 0 && r.y >= 0 &&
                 r.x + r.w <= width && r.y + r.h <= height;
    if (!valid) {
        return Image();
    }

    Image result(r.w, r.h, channels);
    for (int y = 0; y < r.h; y++) {
        for (int x = 0; x < r.w; x++) {
            for (int c = 0; c < channels; c++) {
                result.data[result.indexOf(x, y, c)] = data[indexOf(r.x + x, r.y + y, c)];
            }
        }
    }
    return result;
}

// ------------------------------------------------------------
// Đổi kích thước (dùng cv::resize - được phép theo đề bài).
// Thu nhỏ thì dùng INTER_AREA cho mịn, phóng to dùng INTER_LINEAR.
// ------------------------------------------------------------
// resized: đổi kích thước ảnh (được phép dùng cv::resize theo đề bài).
// CÁCH CHẠY: chọn phương pháp nội suy: THU NHỎ dùng INTER_AREA (lấy trung bình các pixel nguồn bị phủ), PHÓNG TO dùng
//   INTER_LINEAR (nội suy tuyến tính). Đổi Image -> cv::Mat (toMat), gọi cv::resize, đổi ngược (fromMat).
// VÌ SAO INTER_AREA khi thu nhỏ: tránh hiện tượng răng cưa (aliasing) làm mất chi tiết; ảnh sau khi thu nhỏ
//   (ví dụ cắt mặt 250x250 về 24x24, hoặc các mức của kim tự tháp) sạch hơn.
Image Image::resized(int newWidth, int newHeight) const {
    if (isEmpty() || newWidth <= 0 || newHeight <= 0) {
        return Image();
    }

    bool shrinking = (newWidth < width) || (newHeight < height);
    int method = shrinking ? cv::INTER_AREA : cv::INTER_LINEAR;

    cv::Mat src = toMat();
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(newWidth, newHeight), 0, 0, method);
    return fromMat(dst);
}

// ------------------------------------------------------------
// Lật ngang
// ------------------------------------------------------------
// flippedHorizontally: lật ảnh trái <-> phải. Pixel (x, y) trong ảnh gốc thành (width - 1 - x, y) trong ảnh mới.
// VÌ SAO cần: khi huấn luyện, thêm bản lật ngang của mỗi khuôn mặt để NHÂN ĐÔI dữ liệu miễn phí
//   (khuôn mặt gần đối xứng nên bản lật vẫn là một khuôn mặt hợp lệ).
Image Image::flippedHorizontally() const {
    if (isEmpty()) {
        return Image();
    }
    Image result(width, height, channels);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            for (int c = 0; c < channels; c++) {
                result.data[result.indexOf(width - 1 - x, y, c)] = data[indexOf(x, y, c)];
            }
        }
    }
    return result;
}

// ------------------------------------------------------------
// Tô hình chữ nhật
// ------------------------------------------------------------
// fillRect: tô một hình chữ nhật bằng một màu (dùng khi vẽ giao diện, vẽ khung).
// CÁCH CHẠY: cắt hình cho vừa trong ảnh (kẹp x0, y0, x1, y1), rồi gán màu cho từng pixel. Ảnh xám chỉ dùng giá trị red.
// VÌ SAO truy cập data trực tiếp thay vì gọi setPixel: giao diện vẽ lại cả khung hình ~ 1 triệu pixel mỗi lần, nên
//   bỏ bớt phần kiểm tra biên lặp lại (biên đã được kẹp một lần ở trên).
void Image::fillRect(const Rect& r, unsigned char red, unsigned char green, unsigned char blue) {
    if (isEmpty()) {
        return;
    }
    int x0 = std::max(0, r.x);
    int y0 = std::max(0, r.y);
    int x1 = std::min(width, r.x + r.w);
    int y1 = std::min(height, r.y + r.h);
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            int index = indexOf(x, y, 0);
            data[index] = red;
            if (channels == 3) {
                data[index + 1] = green;
                data[index + 2] = blue;
            }
        }
    }
}

// ------------------------------------------------------------
// Dán một ảnh lên ảnh này
// ------------------------------------------------------------
// paste: dán ảnh src lên ảnh này, góc trên-trái của src đặt tại (x, y); phần ra ngoài bị cắt bỏ.
// CÁCH CHẠY: duyệt từng pixel của src, tính vị trí đích; bỏ qua pixel rơi ngoài ảnh. Có 3 trường hợp kênh:
//   (1) cùng số kênh: chép từng kênh; (2) đích màu, nguồn xám: chép giá trị xám vào cả R, G, B;
//   (3) đích xám, nguồn màu: đổi pixel nguồn sang xám bằng cùng công thức toGrayscale.
// VÌ SAO: giao diện ghép ảnh hiển thị, các nút, thanh trạng thái vào một canvas lớn; Visualizer dùng để đặt ảnh vừa khung.
void Image::paste(const Image& src, int x, int y) {
    if (isEmpty() || src.isEmpty()) {
        return;
    }
    for (int sy = 0; sy < src.height; sy++) {
        int dy = y + sy;
        if (dy < 0 || dy >= height) {
            continue;
        }
        for (int sx = 0; sx < src.width; sx++) {
            int dx = x + sx;
            if (dx < 0 || dx >= width) {
                continue;
            }
            int from = src.indexOf(sx, sy, 0);
            int to = indexOf(dx, dy, 0);
            if (channels == src.channels) {
                for (int c = 0; c < channels; c++) {
                    data[to + c] = src.data[from + c];
                }
            } else if (channels == 3) {                       // src xám -> ảnh màu
                data[to] = data[to + 1] = data[to + 2] = src.data[from];
            } else {                                          // src màu -> ảnh xám
                int r = src.data[from], g = src.data[from + 1], b = src.data[from + 2];
                data[to] = static_cast<unsigned char>((299 * r + 587 * g + 114 * b + 500) / 1000);
            }
        }
    }
}

// ------------------------------------------------------------
// Đọc / ghi file
// ------------------------------------------------------------

// cv::imread với IMREAD_COLOR luôn trả về ảnh 3 kênh BGR,
// kể cả khi file gốc là ảnh xám hoặc có kênh alpha.
// load: đọc ảnh từ file (JPG/PNG/BMP). Trả true nếu thành công.
// CÁCH CHẠY: cv::imread với IMREAD_COLOR luôn cho ảnh 3 kênh B, G, R (kể cả khi file gốc là ảnh xám hoặc có kênh
//   trong suốt). Nếu rỗng -> thất bại. Ngược lại fromMat(mat) đổi sang Image (R, G, B).
// VÌ SAO luôn đọc màu rồi mới đổi xám bằng toGrayscale của ta: để bước chuyển xám là CODE CỦA TA, không nhờ OpenCV.
// LƯU Ý WINDOWS: cv::imread thường không đọc được đường dẫn có dấu tiếng Việt; hãy dùng đường dẫn không dấu.
bool Image::load(const std::string& path) {
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);
    if (mat.empty()) {
        return false;
    }
    *this = fromMat(mat);
    return !isEmpty();
}

// save: ghi ảnh ra file (định dạng theo đuôi file). Đổi Image -> cv::Mat bằng toMat() rồi gọi cv::imwrite.
bool Image::save(const std::string& path) const {
    if (isEmpty()) {
        return false;
    }
    return cv::imwrite(path, toMat());
}

// ------------------------------------------------------------
// Chuyển qua lại với cv::Mat
//
// cv::Mat là kiểu ảnh của OpenCV:
//   mat.rows = số hàng  = height
//   mat.cols = số cột   = width
//   mat.ptr<unsigned char>(y) = con trỏ tới đầu hàng y
//   ảnh 3 kênh lưu mỗi pixel là B, G, R (ngược với Image của ta!)
// Ta copy từng pixel, đồng thời đảo B<->R cho đúng quy ước.
// ------------------------------------------------------------
// fromMat: đổi cv::Mat của OpenCV thành Image của ta.
// CÁCH CHẠY: chỉ nhận ảnh 8 bit, 1 hoặc 3 kênh (khác thì trả ảnh rỗng). Với mỗi hàng y lấy con trỏ đầu hàng
//   mat.ptr<unsigned char>(y) rồi chép từng pixel. Ảnh 3 kênh: OpenCV lưu B, G, R nên ta đảo thành R, G, B
//   (row[3x+2] -> R, row[3x+1] -> G, row[3x] -> B).
// VÌ SAO dùng con trỏ đầu hàng thay vì tính chỉ số phẳng: cv::Mat có thể có "đệm" cuối mỗi hàng hoặc là
//   vùng con (ROI) của ảnh lớn hơn, nên các hàng không nhất thiết nối liền nhau trong bộ nhớ.
// VÌ SAO COPY thay vì dùng chung bộ nhớ: Image sở hữu dữ liệu của mình, không phụ thuộc vòng đời của cv::Mat.
Image Image::fromMat(const cv::Mat& mat) {
    if (mat.empty() || mat.depth() != CV_8U) {
        return Image();
    }
    int ch = mat.channels();
    if (ch != 1 && ch != 3) {
        return Image();
    }

    Image img(mat.cols, mat.rows, ch);
    for (int y = 0; y < mat.rows; y++) {
        const unsigned char* row = mat.ptr<unsigned char>(y);
        for (int x = 0; x < mat.cols; x++) {
            if (ch == 1) {
                img.data[img.indexOf(x, y, 0)] = row[x];
            } else {
                img.data[img.indexOf(x, y, 0)] = row[3 * x + 2];  // R
                img.data[img.indexOf(x, y, 1)] = row[3 * x + 1];  // G
                img.data[img.indexOf(x, y, 2)] = row[3 * x + 0];  // B
            }
        }
    }
    return img;
}

// toMat: đổi Image thành cv::Mat (để hiển thị bằng imshow, lưu bằng imwrite, resize bằng cv::resize).
// CÁCH CHẠY: tạo cv::Mat(height, width, 1 hoặc 3 kênh) rồi chép pixel; ảnh màu đảo ngược R, G, B -> B, G, R
//   (làm ngược lại với fromMat). Ảnh rỗng thì trả cv::Mat rỗng.
cv::Mat Image::toMat() const {
    if (isEmpty()) {
        return cv::Mat();
    }

    cv::Mat mat(height, width, channels == 1 ? CV_8UC1 : CV_8UC3);
    for (int y = 0; y < height; y++) {
        unsigned char* row = mat.ptr<unsigned char>(y);
        for (int x = 0; x < width; x++) {
            if (channels == 1) {
                row[x] = data[indexOf(x, y, 0)];
            } else {
                row[3 * x + 0] = data[indexOf(x, y, 2)];  // B
                row[3 * x + 1] = data[indexOf(x, y, 1)];  // G
                row[3 * x + 2] = data[indexOf(x, y, 0)];  // R
            }
        }
    }
    return mat;
}
