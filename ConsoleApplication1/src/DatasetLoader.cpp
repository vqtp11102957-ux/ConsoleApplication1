// TỔNG QUAN FILE DatasetLoader.cpp: cài đặt đọc/chuẩn bị dữ liệu (xem ý tưởng ở DatasetLoader.h).
// Dùng std::filesystem (C++17) để liệt kê thư mục; vì vậy project cần ISO C++17.
#include "DatasetLoader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "Random.h"

namespace fs = std::filesystem;

// isImageFile: file có đuôi ảnh được chấp nhận không (.jpg .jpeg .png .bmp, không phân biệt hoa thường). Đổi đuôi sang chữ thường rồi so sánh.
// VÌ SAO lọc theo đuôi: thư mục dữ liệu thật thường lẫn file khác (ghi chú, Thumbs.db); chỉ đọc file ảnh.
bool DatasetLoader::isImageFile(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) {
        return false;
    }
    std::string ext = path.substr(dot);
    for (size_t i = 0; i < ext.size(); i++) {
        ext[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(ext[i])));
    }
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

// listImages: liệt kê file ảnh trong MỘT thư mục (không đệ quy), XẾP THEO TÊN. Thư mục không tồn tại thì trả danh sách rỗng.
// VÌ SAO xếp theo tên: để thứ tự đọc ổn định giữa các lần chạy (kết quả huấn luyện tái lập được).
std::vector<std::string> DatasetLoader::listImages(const std::string& folder) {
    std::vector<std::string> files;
    std::error_code error;
    if (!fs::is_directory(folder, error)) {
        return files;
    }
    for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        if (it->is_regular_file(error) && isImageFile(it->path().string())) {
            files.push_back(it->path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

// listImagesRecursive: như listImages nhưng đọc cả các thư mục con. Cần cho bộ như LFW (ảnh nằm trong lfw/Ten_Nguoi/...).
std::vector<std::string> DatasetLoader::listImagesRecursive(const std::string& folder) {
    std::vector<std::string> files;
    std::error_code error;
    if (!fs::is_directory(folder, error)) {
        return files;
    }
    for (fs::recursive_directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        if (it->is_regular_file(error) && isImageFile(it->path().string())) {
            files.push_back(it->path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

// centerCrop: cắt hình vuông ở GIỮA ảnh, cạnh = percent% của cạnh NGẮN (percent bị kẹp trong [10, 100]); giữ nguyên màu và độ phân giải.
// VÌ SAO: ảnh cả đầu (như LFW) có nhiều tóc/nền thừa; cắt phần giữa (khoảng 45%) để khuôn mặt chiếm gần hết khung.
Image DatasetLoader::centerCrop(const Image& image, int percent) {
    if (image.isEmpty()) {
        return Image();
    }
    if (percent < 10) percent = 10;
    if (percent > 100) percent = 100;
    int side = std::min(image.getWidth(), image.getHeight()) * percent / 100;
    if (side < 1) side = 1;
    int x = (image.getWidth() - side) / 2;
    int y = (image.getHeight() - side) / 2;
    return image.crop(Rect(x, y, side, side));
}

// prepareFolder: đọc ĐỆ QUY thư mục vào, chọn tối đa maxCount ảnh, cắt giữa theo cropPercent và ghi ra thư mục ra (img_00001.png, ...).
// CÁCH CHẠY:
//   1) Thư mục ra không được nằm TRONG thư mục vào (sẽ đọc lại chính ảnh vừa ghi) -> trả -1.
//   2) Nếu nhiều ảnh hơn maxCount thì chọn ĐỀU NHAU: mục tiêu thứ t bắt đầu tìm từ file t * N / maxCount.
//   3) File nào đọc/ghi lỗi thì thử file kế tiếp CHƯA DÙNG, nên vẫn đủ số lượng nếu còn ảnh tốt; số file lỗi đếm vào `skipped`.
// VÌ SAO chọn đều thay vì lấy từ đầu: danh sách xếp theo tên nên lấy từ đầu sẽ chỉ được vài người đầu tiên (thiên lệch dữ liệu).
int DatasetLoader::prepareFolder(const std::string& inputFolder, const std::string& outputFolder,
                                 int cropPercent, int maxCount, int* skipped) {
    // Thư mục đầu ra không được nằm trong thư mục đầu vào (sẽ đọc lại chính ảnh vừa ghi)
    fs::path in = fs::path(inputFolder).lexically_normal();
    fs::path out = fs::path(outputFolder).lexically_normal();
    fs::path relative = out.lexically_relative(in);
    if (!relative.empty() && *relative.begin() != "..") {
        return -1;
    }
    std::error_code error;
    fs::create_directories(out, error);
    if (error) {
        return -1;
    }

    std::vector<std::string> files = listImagesRecursive(inputFolder);

    // Số ảnh cần lấy; nếu ít hơn số file thì chọn ĐỀU NHAU: mục tiêu thứ t bắt đầu tìm từ file t*N/target.
    // File nào không đọc / không ghi được thì lấy file kế tiếp chưa dùng, nên vẫn đủ số lượng nếu còn ảnh tốt.
    size_t total = files.size();
    size_t target = (maxCount > 0 && total > static_cast<size_t>(maxCount)) ? static_cast<size_t>(maxCount) : total;
    bool sampling = target < total;
    std::vector<bool> used(total, false);

    int written = 0;
    int bad = 0;
    for (size_t t = 0; t < target; t++) {
        size_t start = sampling ? t * total / target : t;
        bool done = false;
        for (size_t offset = 0; offset < total && !done; offset++) {
            size_t index = (start + offset) % total;
            if (used[index]) {
                continue;
            }
            used[index] = true;
            Image image;
            if (!image.load(files[index])) {
                bad++;
                continue;
            }
            Image result = (cropPercent >= 100) ? image : centerCrop(image, cropPercent);
            char name[32];
            std::snprintf(name, sizeof(name), "img_%05d.png", written + 1);
            if (result.save((out / name).string())) {
                written++;
                done = true;
            } else {
                bad++;
            }
        }
    }
    if (skipped != 0) {
        *skipped = bad;
    }
    return written;
}

// Cắt hình vuông lớn nhất ở giữa ảnh xám, rồi thu về size x size.
// prepareFace: ảnh -> xám -> cắt hình vuông lớn nhất ở GIỮA -> thu về size x size (24x24). Đây là bước chuẩn hóa ảnh mặt trước khi học.
// VÌ SAO cắt vuông ở giữa: cửa sổ nhận diện là hình vuông; cắt vuông giữ đúng tỉ lệ khuôn mặt thay vì kéo giãn.
Image DatasetLoader::prepareFace(const Image& image, int size) {
    if (image.isEmpty() || size < 1) {
        return Image();
    }
    Image gray = image.toGrayscale();
    int side = std::min(gray.getWidth(), gray.getHeight());
    int x = (gray.getWidth() - side) / 2;
    int y = (gray.getHeight() - side) / 2;
    Image square = gray.crop(Rect(x, y, side, side));
    if (side == size) {
        return square;
    }
    return square.resized(size, size);
}

// loadPositives: đọc ảnh MẶT từ một thư mục. Nếu có nhiều hơn maxCount thì chọn ĐỀU NHAU trong danh sách đã xếp tên; mỗi ảnh qua prepareFace.
// File hỏng bị bỏ qua và được đếm vào `skipped`.
std::vector<Image> DatasetLoader::loadPositives(const std::string& folder, int windowSize,
                                                int maxCount, int* skipped) {
    std::vector<std::string> files = listImages(folder);
    std::vector<std::string> chosen;
    if (maxCount > 0 && static_cast<int>(files.size()) > maxCount) {
        // chọn đều nhau trong danh sách đã xếp theo tên (tránh chỉ lấy vài người đầu tiên)
        for (int i = 0; i < maxCount; i++) {
            chosen.push_back(files[static_cast<size_t>(i) * files.size() / maxCount]);
        }
    } else {
        chosen = files;
    }

    std::vector<Image> faces;
    int bad = 0;
    for (size_t i = 0; i < chosen.size(); i++) {
        Image img;
        if (img.load(chosen[i])) {
            faces.push_back(prepareFace(img, windowSize));
        } else {
            bad++;
        }
    }
    if (skipped != 0) {
        *skipped = bad;
    }
    return faces;
}

// loadNegativeImages: đọc ảnh NỀN (kích thước tùy ý) và đổi sang xám (giữ nguyên kích thước để sau này cắt nhiều cửa sổ). Cũng chọn đều nếu nhiều hơn maxImages.
std::vector<Image> DatasetLoader::loadNegativeImages(const std::string& folder, int maxImages, int* skipped) {
    std::vector<std::string> files = listImages(folder);
    if (maxImages > 0 && static_cast<int>(files.size()) > maxImages) {
        std::vector<std::string> chosen;
        for (int i = 0; i < maxImages; i++) {
            chosen.push_back(files[static_cast<size_t>(i) * files.size() / maxImages]);
        }
        files = chosen;
    }

    std::vector<Image> images;
    int bad = 0;
    for (size_t i = 0; i < files.size(); i++) {
        Image img;
        if (img.load(files[i])) {
            images.push_back(img.toGrayscale());
        } else {
            bad++;
        }
    }
    if (skipped != 0) {
        *skipped = bad;
    }
    return images;
}

// sampleNegativeWindows: cắt các cửa sổ nền 24x24 từ các ảnh nền.
// CÁCH CHẠY: lặp theo "vòng"; mỗi vòng lấy MỘT cửa sổ từ MỖI ảnh (luân phiên) cho đến khi đủ windowsPerImage vòng hoặc maxTotal cửa sổ.
//   Mỗi cửa sổ: chọn cạnh = 24 * 1,25^k (k ngẫu nhiên sao cho còn vừa ảnh), chọn vị trí ngẫu nhiên, cắt rồi thu về 24x24.
// VÌ SAO luân phiên từng ảnh: để mỗi ảnh đóng góp như nhau thay vì vài ảnh đầu chiếm hết số cửa sổ.
// VÌ SAO dùng Random có seed: cùng seed cho đúng cùng tập cửa sổ (huấn luyện tái lập được). Ảnh nhỏ hơn cửa sổ bị bỏ qua.
std::vector<Image> DatasetLoader::sampleNegativeWindows(const std::vector<Image>& images, int windowSize,
                                                        int windowsPerImage, int maxTotal, unsigned int seed) {
    std::vector<Image> windows;
    Random random(seed);

    for (int round = 0; round < windowsPerImage; round++) {
        bool addedAny = false;
        for (size_t i = 0; i < images.size(); i++) {
            if (maxTotal > 0 && static_cast<int>(windows.size()) >= maxTotal) {
                return windows;
            }
            const Image& img = images[i];
            int shortSide = std::min(img.getWidth(), img.getHeight());
            if (shortSide < windowSize) {
                continue;
            }

            // Chọn kích thước cửa sổ cắt: windowSize * 1.25^k, vừa trong ảnh
            int maxLevel = 0;
            while (windowSize * std::pow(1.25, maxLevel + 1) <= shortSide) {
                maxLevel++;
            }
            int level = random.nextInt(maxLevel + 1);
            int side = static_cast<int>(std::floor(windowSize * std::pow(1.25, level) + 0.5));
            if (side > shortSide) {
                side = shortSide;
            }
            int x = random.nextInt(img.getWidth() - side + 1);
            int y = random.nextInt(img.getHeight() - side + 1);

            Image piece = img.crop(Rect(x, y, side, side));
            windows.push_back(side == windowSize ? piece : piece.resized(windowSize, windowSize));
            addedAny = true;
        }
        if (!addedAny) {
            break;
        }
    }
    return windows;
}
