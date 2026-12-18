// TỔNG QUAN FILE FeatureGenerator.cpp: cài đặt việc sinh danh sách feature (xem ý tưởng ở FeatureGenerator.h).
#include "FeatureGenerator.h"

// Tham số < 1 sẽ bị đưa về 1 để vòng lặp không bị treo.
// Constructor: lưu 4 tham số (cỡ cửa sổ, bước vị trí, bước kích thước, ô nhỏ nhất). Tham số nhỏ hơn 1 được đưa về 1
// để các vòng lặp bên dưới không bị lặp vô hạn (bước 0 sẽ không bao giờ tiến lên).
FeatureGenerator::FeatureGenerator(int windowSize_, int positionStep_,
                                   int sizeStep_, int minCellSize_)
    : windowSize(windowSize_), positionStep(positionStep_),
      sizeStep(sizeStep_), minCellSize(minCellSize_) {
    if (windowSize < 1) windowSize = 1;
    if (positionStep < 1) positionStep = 1;
    if (sizeStep < 1) sizeStep = 1;
    if (minCellSize < 1) minCellSize = 1;
}

int FeatureGenerator::getWindowSize() const { return windowSize; }
int FeatureGenerator::getPositionStep() const { return positionStep; }
int FeatureGenerator::getSizeStep() const { return sizeStep; }
int FeatureGenerator::getMinCellSize() const { return minCellSize; }

// Với một loại feature (có across x down ô):
//   thử mọi kích thước ô, rồi mọi vị trí sao cho feature nằm trọn trong cửa sổ.
// addAllOfType: thêm MỌI feature của một loại vào danh sách.
// CÁCH CHẠY (bốn vòng lặp lồng nhau):
//   với cellW từ minCellSize, mỗi lần tăng sizeStep, miễn là cellW * (số ô ngang) <= windowSize
//     với cellH tương tự theo chiều dọc
//       với y từ 0, mỗi lần tăng positionStep, miễn là feature còn nằm trong cửa sổ (y + tổng cao <= windowSize)
//         với x tương tự
//           thêm HaarFeature(type, x, y, cellW, cellH)
// VÌ SAO tạo một feature "mẫu" ở đầu hàm: chỉ để hỏi số ô ngang/dọc của loại feature, tránh viết bảng số riêng.
// KẾT QUẢ cấu hình mặc định (24, 2, 2, 4): TWO_H 1.650 + TWO_V 1.650 + THREE_H 792 + THREE_V 792 + FOUR 625 = 5.509.
void FeatureGenerator::addAllOfType(HaarType type, std::vector<HaarFeature>& features) const {
    HaarFeature sample(type, 0, 0, 1, 1);      // chỉ để hỏi số ô across/down
    int across = sample.cellsAcross();
    int down = sample.cellsDown();

    for (int cellW = minCellSize; cellW * across <= windowSize; cellW += sizeStep) {
        for (int cellH = minCellSize; cellH * down <= windowSize; cellH += sizeStep) {
            int totalW = cellW * across;
            int totalH = cellH * down;

            for (int y = 0; y + totalH <= windowSize; y += positionStep) {
                for (int x = 0; x + totalW <= windowSize; x += positionStep) {
                    features.push_back(HaarFeature(type, x, y, cellW, cellH));
                }
            }
        }
    }
}

// generate: sinh danh sách đầy đủ bằng cách gọi addAllOfType lần lượt cho 5 loại. Danh sách được NHÓM THEO LOẠI
//   (chỉ số 0..1649 là TWO_HORIZONTAL, ...), nên chỉ số feature trong báo cáo huấn luyện/giao diện cho biết loại.
std::vector<HaarFeature> FeatureGenerator::generate() const {
    std::vector<HaarFeature> features;
    addAllOfType(TWO_HORIZONTAL, features);
    addAllOfType(TWO_VERTICAL, features);
    addAllOfType(THREE_HORIZONTAL, features);
    addAllOfType(THREE_VERTICAL, features);
    addAllOfType(FOUR_RECT, features);
    return features;
}
