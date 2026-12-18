#ifndef DATASETLOADER_H
#define DATASETLOADER_H

// ============================================================
// DatasetLoader.h - Đọc dataset từ thư mục
//
//   dataset/
//     positive/   ảnh khuôn mặt (nên là ảnh đã cắt sát mặt)
//     negative/   ảnh KHÔNG có khuôn mặt (phong cảnh, đồ vật, ... kích thước tùy ý)
//
// Ảnh mặt được đưa về xám, cắt vuông ở giữa, rồi thu về windowSize x windowSize.
// Ảnh nền được cắt ra NHIỀU cửa sổ windowSize x windowSize ở nhiều vị trí và tỉ lệ.
// ============================================================

// TỔNG QUAN class DatasetLoader: ĐỌC và CHUẨN BỊ dữ liệu từ thư mục cho huấn luyện.
// ẢNH MẶT (positive): xám -> cắt hình vuông lớn nhất ở GIỮA -> thu về 24x24. Ảnh nên đã được cắt sát khuôn mặt.
// ẢNH NỀN (negative): kích thước tùy ý; từ mỗi ảnh cắt NHIỀU cửa sổ 24x24 ở nhiều vị trí và nhiều tỉ lệ (24 * 1,25^k).
// VÌ SAO nền cần nhiều tỉ lệ: lúc nhận diện, cửa sổ 24x24 được áp lên các mức thu nhỏ của ảnh, nên mẫu nền cũng phải đa dạng tỉ lệ.
// CÁC HÀM prepareFolder/centerCrop: chuẩn bị bộ ảnh có sẵn (ví dụ LFW có ảnh cả đầu và nằm trong thư mục con theo từng người).
// TẤT CẢ là hàm static: class chỉ gom các việc liên quan, không cần tạo đối tượng.
#include <string>
#include <vector>
#include "Image.h"

class DatasetLoader {
public:
    // Đuôi file ảnh được chấp nhận: .jpg .jpeg .png .bmp (không phân biệt hoa thường).
    static bool isImageFile(const std::string& path);

    // Danh sách file ảnh trong thư mục, xếp theo tên. Thư mục không tồn tại -> danh sách rỗng.
    static std::vector<std::string> listImages(const std::string& folder);

    // Như listImages nhưng đọc cả các thư mục con (ví dụ LFW: lfw/Ten_Nguoi/Ten_Nguoi_0001.jpg).
    static std::vector<std::string> listImagesRecursive(const std::string& folder);

    // Cắt hình vuông ở GIỮA ảnh, cạnh = percent% của cạnh ngắn (percent trong [10, 100]; 100 = hình vuông lớn nhất).
    // Giữ nguyên màu và độ phân giải.
    static Image centerCrop(const Image& image, int percent);

    // Chuẩn bị dữ liệu từ một bộ ảnh có sẵn: đọc đệ quy inputFolder, (nếu nhiều hơn maxCount thì chọn ĐỀU NHAU),
    // cắt giữa theo cropPercent, ghi ra outputFolder với tên img_00001.png, img_00002.png, ...
    // Trả về số ảnh đã ghi, hoặc -1 nếu outputFolder nằm trong inputFolder / không tạo được.
    // skipped (nếu có) nhận số file không đọc hoặc không ghi được.
    static int prepareFolder(const std::string& inputFolder, const std::string& outputFolder,
                             int cropPercent, int maxCount, int* skipped = 0);

    // Ảnh -> xám -> cắt vuông ở giữa -> thu về size x size.
    static Image prepareFace(const Image& image, int size);

    // Đọc ảnh mặt. Nếu có nhiều hơn maxCount ảnh thì chọn đều nhau (maxCount <= 0: lấy hết).
    // skipped (nếu có) nhận số file không đọc được.
    static std::vector<Image> loadPositives(const std::string& folder, int windowSize,
                                            int maxCount, int* skipped = 0);

    // Đọc ảnh nền (đổi sang xám). maxImages <= 0: lấy hết.
    static std::vector<Image> loadNegativeImages(const std::string& folder, int maxImages,
                                                 int* skipped = 0);

    // Cắt cửa sổ ngẫu nhiên (luân phiên từng ảnh) ở nhiều tỉ lệ, thu về windowSize x windowSize.
    // Mỗi ảnh cho tối đa windowsPerImage cửa sổ; tổng cộng tối đa maxTotal. Ảnh nhỏ hơn cửa sổ bị bỏ qua.
    static std::vector<Image> sampleNegativeWindows(const std::vector<Image>& images, int windowSize,
                                                    int windowsPerImage, int maxTotal, unsigned int seed);
};

#endif
