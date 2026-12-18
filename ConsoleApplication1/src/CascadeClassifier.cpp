// TỔNG QUAN FILE CascadeClassifier.cpp: cài đặt cascade (xem ý tưởng ở CascadeClassifier.h).
// THỨ TỰ: constructor và xây dựng (addStage) -> thông tin -> PHÂN LOẠI MỘT CỬA SỔ (classifyWindow) -> lưu/đọc model.
#include "CascadeClassifier.h"

#include <cmath>
#include <iomanip>
#include <limits>

// ------------------------------------------------------------
// Constructor và xây dựng
// ------------------------------------------------------------

// Constructor: kích thước cửa sổ (mặc định 24) và ngưỡng sigma tối thiểu minSigma (mặc định 4). Giá trị không hợp lệ được đưa về mức an toàn
// (cửa sổ >= 1, minSigma >= 0). Một cascade mới là RỖNG: chưa có tầng nào.
CascadeClassifier::CascadeClassifier(int windowSize_, double minSigma_)
    : windowSize(windowSize_), minSigma(minSigma_), stages() {
    if (windowSize < 1) {
        windowSize = 1;
    }
    if (minSigma < 0.0) {
        minSigma = 0.0;
    }
}

// addStage: thêm một tầng vào CUỐI chuỗi. Thứ tự tầng là thứ tự chạy: Trainer thêm tầng đã huấn luyện vào đúng thứ tự (tầng 1 nhỏ nhất).
void CascadeClassifier::addStage(const StrongClassifier& stage) {
    stages.push_back(stage);
}

void CascadeClassifier::clear() {
    stages.clear();
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

int CascadeClassifier::getWindowSize() const { return windowSize; }
double CascadeClassifier::getMinSigma() const { return minSigma; }

void CascadeClassifier::setMinSigma(double newMinSigma) {
    minSigma = (newMinSigma < 0.0) ? 0.0 : newMinSigma;
}

int CascadeClassifier::stageCount() const { return static_cast<int>(stages.size()); }
const StrongClassifier& CascadeClassifier::getStage(int index) const { return stages[index]; }

int CascadeClassifier::totalWeakCount() const {
    int total = 0;
    for (size_t i = 0; i < stages.size(); i++) {
        total += stages[i].size();
    }
    return total;
}

// summary: một dòng tóm tắt cấu trúc, ví dụ "3 tang [2, 5, 10], tong 17 weak classifier" (số weak classifier của từng tầng).
std::string CascadeClassifier::summary() const {
    std::string text = std::to_string(stages.size()) + " tang [";
    for (size_t i = 0; i < stages.size(); i++) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(stages[i].size());
    }
    text += "], tong " + std::to_string(totalWeakCount()) + " weak classifier";
    return text;
}

// ------------------------------------------------------------
// Phân loại một cửa sổ
//
//   1. Cửa sổ ngoài ảnh -> loại.
//   2. Tính sigma MỘT lần cho cả cửa sổ. Quá phẳng -> loại ngay.
//   3. Lần lượt qua từng tầng. Tầng nào loại thì DỪNG, không chạy tầng sau.
//   4. Qua hết mọi tầng -> MẶT.
// ------------------------------------------------------------
// classifyWindow: HÀM QUYẾT ĐỊNH "cửa sổ này có phải khuôn mặt không". Được gọi cho MỖI cửa sổ của MỌI mức kim tự tháp.
// CÁCH CHẠY:
//   1) Cửa sổ nằm ngoài ảnh -> loại (không bao giờ đọc ngoài bảng).
//   2) Tính sigma của cửa sổ MỘT LẦN bằng ii.windowStdDev; sigma < minSigma (vùng phẳng) -> loại ngay, không chạy tầng nào.
//   3) Lần lượt từng tầng: nếu tầng loại thì GHI tầng đó (rejectedAtStage) và DỪNG - các tầng sau không chạy (đây là chỗ tiết kiệm thời gian).
//   4) Qua hết mọi tầng -> trả true (là mặt).
// VÌ SAO tham số trace là CON TRỎ MẶC ĐỊNH nullptr: bình thường truyền không để chạy nhanh nhất; khi trình diễn thì truyền một WindowTrace
//   để ghi lại từng tầng. Cùng một hàm cho cả hai nên phần demo luôn khớp với phần nhận diện thật.
// TÍNH CHẤT (đã kiểm tra bằng test): kết quả == "qua TẤT CẢ các tầng"; đổi thứ tự tầng không đổi kết quả, chỉ đổi số tầng phải chạy.
bool CascadeClassifier::classifyWindow(const IntegralImage& ii, int offsetX, int offsetY,
                                       WindowTrace* trace) const {
    Rect box(offsetX, offsetY, windowSize, windowSize);
    if (trace != 0) {
        *trace = WindowTrace();
        trace->box = box;
    }

    bool inside = offsetX >= 0 && offsetY >= 0 &&
                  offsetX + windowSize <= ii.getWidth() &&
                  offsetY + windowSize <= ii.getHeight();
    if (!inside) {
        return false;
    }

    double sigma = ii.windowStdDev(box);
    if (trace != 0) {
        trace->sigma = sigma;
    }
    if (sigma < minSigma) {
        if (trace != 0) {
            trace->flatRejected = true;
        }
        return false;
    }

    for (size_t s = 0; s < stages.size(); s++) {
        bool passed;
        if (trace != 0) {
            StageTrace stageTrace = stages[s].explain(ii, offsetX, offsetY, sigma);
            passed = stageTrace.passed;
            trace->stages.push_back(stageTrace);
        } else {
            passed = stages[s].predict(ii, offsetX, offsetY, sigma);
        }
        if (!passed) {
            if (trace != 0) {
                trace->rejectedAtStage = static_cast<int>(s);
            }
            return false;
        }
    }

    if (trace != 0) {
        trace->accepted = true;
    }
    return true;
}

// ------------------------------------------------------------
// Lưu / đọc
// ------------------------------------------------------------

// save: ghi MODEL ra văn bản (đây chính là nội dung file model/model.txt):
//   VJ_MODEL 1 / WINDOW 24 / MINSIGMA 4 / STAGES n, rồi với mỗi tầng: "STAGE i" và nội dung StrongClassifier::save.
// VÌ SAO có số phiên bản "VJ_MODEL 1": để sau này đổi định dạng vẫn nhận ra file cũ.
void CascadeClassifier::save(std::ostream& out) const {
    std::streamsize oldPrecision = out.precision();
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "VJ_MODEL 1\n";
    out << "WINDOW " << windowSize << "\n";
    out << "MINSIGMA " << minSigma << "\n";
    out << "STAGES " << stages.size() << "\n";
    out.precision(oldPrecision);
    for (size_t s = 0; s < stages.size(); s++) {
        out << "STAGE " << s << "\n";
        stages[s].save(out);
    }
}

// load: đọc model từ văn bản. Kiểm tra CHẶT từng bước: đúng chữ VJ_MODEL và phiên bản 1; cửa sổ trong 1..1000; minSigma hợp lệ; số tầng
// trong 0..1000; mỗi tầng có đúng "STAGE i" với i đúng thứ tự; và MỌI weak classifier phải có feature nằm trọn trong cửa sổ
// (fitsInWindow) - nếu không file hỏng hoặc sai kích thước cửa sổ, và tìm feature ngoài cửa sổ sẽ đọc ngoài bảng tích lũy.
// Mọi thứ đọc vào biến tạm; chỉ khi toàn bộ hợp lệ mới thay thế model hiện tại, nên nạp file hỏng không làm mất model đang dùng.
bool CascadeClassifier::load(std::istream& in) {
    std::string keyModel, keyWindow, keySigma, keyStages;
    int version, newWindow;
    double newMinSigma;
    long stageTotal;

    in >> keyModel >> version >> keyWindow >> newWindow >> keySigma >> newMinSigma >> keyStages >> stageTotal;
    bool headerOk = !in.fail() && keyModel == "VJ_MODEL" && version == 1 &&
                    keyWindow == "WINDOW" && newWindow >= 1 && newWindow <= 1000 &&
                    keySigma == "MINSIGMA" && std::isfinite(newMinSigma) && newMinSigma >= 0.0 &&
                    keyStages == "STAGES" && stageTotal >= 0 && stageTotal <= 1000;
    if (!headerOk) {
        return false;
    }

    std::vector<StrongClassifier> loaded;
    for (long s = 0; s < stageTotal; s++) {
        std::string keyStage;
        long index;
        in >> keyStage >> index;
        if (in.fail() || keyStage != "STAGE" || index != s) {
            return false;
        }
        StrongClassifier stage;
        if (!stage.load(in)) {
            return false;
        }
        // Mọi feature phải nằm trọn trong cửa sổ, nếu không file bị hỏng / sai kích thước.
        for (int w = 0; w < stage.size(); w++) {
            if (!stage.getWeak(w).getFeature().fitsInWindow(newWindow)) {
                return false;
            }
        }
        loaded.push_back(stage);
    }

    windowSize = newWindow;
    minSigma = newMinSigma;
    stages = loaded;
    return true;
}
