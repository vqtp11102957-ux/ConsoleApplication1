// TỔNG QUAN FILE StrongClassifier.cpp: cài đặt tầng phân loại mạnh (xem ý tưởng ở StrongClassifier.h).
// THỨ TỰ: constructor -> thông tin (tổng alpha, ngưỡng) -> CHẤM ĐIỂM (score/predict/explain) -> đánh giá trên tập mẫu
//   -> CHỈNH NGƯỠNG (calibrate) -> lưu/đọc.
#include "StrongClassifier.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <string>

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

StrongClassifier::StrongClassifier() : weaks(), threshold(0.0) {
}

// Constructor từ danh sách weak classifier (kết quả của AdaBoost): lưu danh sách rồi đặt ngưỡng = NGƯỠNG MẶC ĐỊNH (nửa tổng alpha).
// (Constructor mặc định ở trên tạo tầng RỖNG: không có weak classifier, score 0, ngưỡng 0, nên cho qua mọi cửa sổ.)
StrongClassifier::StrongClassifier(const std::vector<WeakClassifier>& weakClassifiers)
    : weaks(weakClassifiers), threshold(0.0) {
    threshold = getDefaultThreshold();
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

int StrongClassifier::size() const { return static_cast<int>(weaks.size()); }
const WeakClassifier& StrongClassifier::getWeak(int index) const { return weaks[index]; }

// getSumAlpha: tổng alpha của mọi weak classifier = điểm TỐI ĐA có thể đạt (khi mọi phiếu đều là 1).
// getDefaultThreshold = 0,5 * tổng này.
double StrongClassifier::getSumAlpha() const {
    double sum = 0.0;
    for (size_t i = 0; i < weaks.size(); i++) {
        sum += weaks[i].getAlpha();
    }
    return sum;
}

double StrongClassifier::getDefaultThreshold() const { return 0.5 * getSumAlpha(); }
double StrongClassifier::getThreshold() const { return threshold; }
void StrongClassifier::setThreshold(double newThreshold) { threshold = newThreshold; }

// ------------------------------------------------------------
// Chấm điểm
// ------------------------------------------------------------

// score = tổng (alpha * phiếu) của mọi weak classifier.
// score: CHẤM ĐIỂM một cửa sổ: tổng alpha_t * phiếu_t. Chạy lần lượt từng weak classifier (mỗi cái tính giá trị feature, chuẩn hóa
// bằng sigma, bỏ phiếu 0/1). sigma của cửa sổ do BÊN GỌI tính một lần rồi truyền vào (để nhiều tầng dùng chung, không tính lại).
// Thứ tự cộng cố định (từ weak classifier đầu đến cuối) nên kết quả số thực luôn GIỐNG HỆT giữa huấn luyện và nhận diện.
double StrongClassifier::score(const IntegralImage& ii, int offsetX, int offsetY, double sigma) const {
    double total = 0.0;
    for (size_t i = 0; i < weaks.size(); i++) {
        total += weaks[i].getAlpha() * weaks[i].predict(ii, offsetX, offsetY, sigma);
    }
    return total;
}

// predict: cửa sổ có đi qua tầng này không = (score >= ngưỡng). CascadeClassifier gọi hàm này cho từng tầng.
bool StrongClassifier::predict(const IntegralImage& ii, int offsetX, int offsetY, double sigma) const {
    return score(ii, offsetX, offsetY, sigma) >= threshold;
}

// explain: làm như score/predict nhưng giữ lại phiếu và đóng góp của TỪNG weak classifier (qua WeakClassifier::explain) cùng score,
// tổng alpha, ngưỡng, kết quả. Dùng để trình diễn từng bước, không dùng khi chạy thật (chậm hơn một chút).
StageTrace StrongClassifier::explain(const IntegralImage& ii, int offsetX, int offsetY, double sigma) const {
    StageTrace trace;
    trace.score = 0.0;
    for (size_t i = 0; i < weaks.size(); i++) {
        WeakTrace w = weaks[i].explain(ii, offsetX, offsetY, sigma);
        trace.score += w.alpha * w.vote;
        trace.weaks.push_back(w);
    }
    trace.sumAlpha = getSumAlpha();
    trace.threshold = threshold;
    trace.passed = (trace.score >= threshold);
    return trace;
}

// ------------------------------------------------------------
// Đánh giá trên tập mẫu
// ------------------------------------------------------------

// computeRates: cho TỪNG mẫu của một TrainingSet đi qua predict, đếm mặt nhận đúng và nền nhận nhầm rồi tính các tỉ lệ.
// Dùng để báo cáo chất lượng của tầng sau khi huấn luyện/chỉnh ngưỡng (ví dụ "giữ lại 99,5% mặt kiểm định").
RateStats StrongClassifier::computeRates(const TrainingSet& data) const {
    RateStats stats;
    stats.faceCount = 0;
    stats.nonFaceCount = 0;
    stats.faceAccepted = 0;
    stats.nonFaceAccepted = 0;

    for (int i = 0; i < data.size(); i++) {
        bool accepted = predict(data.getImage(i), 0, 0, data.getSigma(i));
        if (data.getLabel(i) == FACE) {
            stats.faceCount++;
            if (accepted) stats.faceAccepted++;
        } else {
            stats.nonFaceCount++;
            if (accepted) stats.nonFaceAccepted++;
        }
    }

    stats.detectionRate = (stats.faceCount > 0) ? static_cast<double>(stats.faceAccepted) / stats.faceCount : 0.0;
    stats.falsePositiveRate = (stats.nonFaceCount > 0) ? static_cast<double>(stats.nonFaceAccepted) / stats.nonFaceCount : 0.0;
    int total = stats.faceCount + stats.nonFaceCount;
    int wrong = (stats.faceCount - stats.faceAccepted) + stats.nonFaceAccepted;
    stats.errorRate = (total > 0) ? static_cast<double>(wrong) / total : 0.0;
    return stats;
}

// ------------------------------------------------------------
// Chọn ngưỡng cao nhất mà vẫn giữ được tỉ lệ mặt yêu cầu.
//
// Tính điểm của mọi mẫu FACE, xếp tăng dần: s[0] <= s[1] <= ... <= s[m-1].
// Cho phép k mặt có điểm thấp nhất bị loại, với k = floor((1 - rate) * m).
// Đặt ngưỡng = s[k]: các mặt có điểm >= s[k] đều đi qua (ít nhất m - k mặt).
// ------------------------------------------------------------
// calibrateThreshold: chọn ngưỡng CAO NHẤT mà tầng vẫn giữ lại ít nhất targetDetectionRate các mẫu MẶT trong tập được đưa vào.
// CÁCH CHẠY:
//   1) Tính score của mọi mẫu mặt, sắp xếp tăng dần: s[0] <= s[1] <= ... <= s[m-1].
//   2) Số mặt được phép bỏ: k = floor((1 - target) * m + 1e-9)   (cộng 1e-9 để (1 - 0,9) * 10 không rơi xuống 0,9999...).
//   3) Đặt ngưỡng = s[k]: mọi mặt có score >= s[k] đều qua, tức ít nhất m - k mặt.
//   Ví dụ 100 mặt, target 0,99: k = 1, ngưỡng là điểm của mặt thấp thứ hai; 99 mặt qua, 1 mặt bị loại.
// VÌ SAO chọn ngưỡng CAO NHẤT có thể: ngưỡng càng cao càng ít cửa sổ nền lọt qua (tầng lọc tốt hơn) trong khi vẫn giữ đủ mặt.
// VÌ SAO phải dùng tập mặt KIỂM ĐỊNH riêng (do Trainer truyền vào): ngưỡng chỉnh trên chính dữ liệu đã học luôn lạc quan.
//   Đo thực tế: giữ 100% mặt huấn luyện nhưng chỉ khoảng 88% mặt mới.
// BIÊN: luôn giữ ít nhất 1 mặt (k <= m - 1); tập không có mặt thì trả false và không đổi ngưỡng.
bool StrongClassifier::calibrateThreshold(const TrainingSet& data, double targetDetectionRate) {
    std::vector<double> faceScores;
    for (int i = 0; i < data.size(); i++) {
        if (data.getLabel(i) == FACE) {
            faceScores.push_back(score(data.getImage(i), 0, 0, data.getSigma(i)));
        }
    }
    if (faceScores.empty()) {
        return false;
    }
    std::sort(faceScores.begin(), faceScores.end());

    if (targetDetectionRate < 0.0) targetDetectionRate = 0.0;
    if (targetDetectionRate > 1.0) targetDetectionRate = 1.0;

    int m = static_cast<int>(faceScores.size());
    int k = static_cast<int>(std::floor((1.0 - targetDetectionRate) * m + 1e-9));
    if (k > m - 1) {
        k = m - 1;                     // luôn giữ ít nhất một mặt
    }
    threshold = faceScores[k];
    return true;
}

// ------------------------------------------------------------
// Lưu / đọc
// ------------------------------------------------------------

// save: ghi tầng ra văn bản: dòng "THRESHOLD <ngưỡng>", dòng "WEAKS <số weak>", rồi mỗi weak classifier một dòng.
// CascadeClassifier gọi hàm này cho từng tầng. Số thực ghi 17 chữ số để đọc lại đúng từng bit.
void StrongClassifier::save(std::ostream& out) const {
    std::streamsize oldPrecision = out.precision();
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "THRESHOLD " << threshold << "\n";
    out << "WEAKS " << weaks.size() << "\n";
    out.precision(oldPrecision);
    for (size_t i = 0; i < weaks.size(); i++) {
        weaks[i].save(out);
    }
}

// load: đọc lại một tầng. Đọc tiêu đề (THRESHOLD, WEAKS), kiểm tra ngưỡng là số hữu hạn và số weak trong 0..100000, rồi đọc từng
// weak classifier. Mọi thứ đọc vào biến TẠM; chỉ khi tất cả hợp lệ mới gán vào đối tượng, nên file hỏng không làm hỏng tầng hiện tại.
bool StrongClassifier::load(std::istream& in) {
    std::string keyThreshold, keyWeaks;
    double newThreshold;
    long count;

    in >> keyThreshold >> newThreshold >> keyWeaks >> count;
    bool headerOk = !in.fail() && keyThreshold == "THRESHOLD" && keyWeaks == "WEAKS" &&
                    std::isfinite(newThreshold) && count >= 0 && count <= 100000;
    if (!headerOk) {
        return false;
    }

    std::vector<WeakClassifier> loaded;
    for (long i = 0; i < count; i++) {
        WeakClassifier w;
        if (!w.load(in)) {
            return false;
        }
        loaded.push_back(w);
    }

    weaks = loaded;
    threshold = newThreshold;
    return true;
}
