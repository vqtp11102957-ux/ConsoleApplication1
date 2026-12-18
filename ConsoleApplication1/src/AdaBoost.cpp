// TỔNG QUAN FILE AdaBoost.cpp: cài đặt AdaBoost (xem ý tưởng ở AdaBoost.h).
// THỨ TỰ: hằng số -> trọng số khởi tạo/chuẩn hóa -> chuẩn bị (giá trị feature, sắp xếp) -> chọn feature tốt nhất của một vòng -> train().
#include "AdaBoost.h"

#include <cmath>
#include <string>

// Lỗi nhỏ nhất được phép dùng để tính alpha (tránh chia cho 0 / log(vô cực)).
// MIN_ERROR: nếu một feature đoán ĐÚNG HẾT (epsilon = 0) thì alpha = ln(1/0) là vô cực và beta = 0 làm mọi trọng số về 0.
// Nên chặn epsilon tối thiểu 1e-10 (khi đó alpha vào khoảng 23).
static const double MIN_ERROR = 1e-10;

// Nếu lỗi tốt nhất >= 0.5 - STOP_MARGIN thì coi như không còn feature nào có ích.
// STOP_MARGIN: nếu feature TỐT NHẤT cũng chỉ có epsilon >= 0,5 (ngang đoán ngẫu nhiên) thì không còn feature nào có ích -> dừng sớm
// (thay vì thêm weak classifier vô dụng). Biên 1e-9 để so sánh số thực với 0,5 an toàn.
static const double STOP_MARGIN = 1e-9;

AdaBoost::AdaBoost(int rounds_) : rounds(rounds_) {
}

int AdaBoost::getRounds() const { return rounds; }

// ------------------------------------------------------------
// Trọng số
// ------------------------------------------------------------

// initialWeights: BƯỚC 1 của AdaBoost - trọng số ban đầu. Mỗi mẫu MẶT được 1/(2 * số mặt), mỗi mẫu NỀN được 1/(2 * số nền).
// VÌ SAO không phải 1/N: số mặt và số nền thường rất chênh lệch; cách chia này cho HAI LỚP có tổng trọng số bằng nhau (0,5 mỗi lớp),
//   nên thuật toán không "lười" đoán toàn bộ là lớp đông hơn. (Đúng như bài báo Viola-Jones.)
std::vector<double> AdaBoost::initialWeights(const std::vector<Label>& labels) {
    int faces = 0;
    for (size_t i = 0; i < labels.size(); i++) {
        if (labels[i] == FACE) faces++;
    }
    int nonFaces = static_cast<int>(labels.size()) - faces;

    std::vector<double> weights(labels.size(), 0.0);
    for (size_t i = 0; i < labels.size(); i++) {
        if (labels[i] == FACE) {
            weights[i] = 1.0 / (2.0 * faces);
        } else {
            weights[i] = 1.0 / (2.0 * nonFaces);
        }
    }
    return weights;
}

// normalizeWeights: chia mọi trọng số cho tổng để tổng bằng 1. Làm ở đầu mỗi vòng và sau khi cập nhật, để epsilon (tổng trọng số
// các mẫu sai) luôn nằm trong [0, 1] và có nghĩa như một XÁC SUẤT lỗi.
void AdaBoost::normalizeWeights(std::vector<double>& weights) {
    double sum = 0.0;
    for (size_t i = 0; i < weights.size(); i++) {
        sum += weights[i];
    }
    if (sum <= 0.0) {
        return;
    }
    for (size_t i = 0; i < weights.size(); i++) {
        weights[i] /= sum;
    }
}

// ------------------------------------------------------------
// Chuẩn bị: tính trước giá trị feature và thứ tự sắp xếp
// ------------------------------------------------------------

// values[f][i] = giá trị đã chuẩn hóa của feature f trên mẫu i.
// Giá trị này KHÔNG phụ thuộc trọng số nên chỉ cần tính một lần cho mọi vòng.
// computeFeatureValues: tính values[f][i] = giá trị ĐÃ CHUẨN HÓA của feature f trên mẫu i, cho MỌI feature và MỌI mẫu.
// VÌ SAO tính MỘT lần ở đầu: giá trị feature KHÔNG phụ thuộc trọng số, mà trọng số là thứ duy nhất thay đổi giữa các vòng.
//   Nếu tính lại mỗi vòng sẽ lãng phí hàng chục lần công sức.
// GIÁ PHẢI TRẢ: bộ nhớ khoảng (8 byte giá trị + 4 byte thứ tự) = 12 byte cho mỗi cặp (feature, mẫu).
//   5.509 feature x 3.500 mẫu x 12 byte ~ 230 MB. Đó là lý do phiên bản PBL2 giới hạn số mẫu mỗi tầng.
// TIẾN TRÌNH: cứ mỗi 128 feature báo tiến trình (0 đến 30%) và hỏi người dùng có hủy không; hủy thì trả false.
bool AdaBoost::computeFeatureValues(const TrainingSet& data,
                                    const std::vector<HaarFeature>& features,
                                    std::vector<std::vector<double> >& values,
                                    ProgressListener* listener) {
    int n = data.size();
    values.assign(features.size(), std::vector<double>(n, 0.0));
    for (size_t f = 0; f < features.size(); f++) {
        for (int i = 0; i < n; i++) {
            long long raw = features[f].compute(data.getImage(i));
            values[f][i] = WeakClassifier::normalize(raw, data.getSigma(i));
        }
        if (listener != 0 && f % 128 == 0) {
            int percent = static_cast<int>(30 * f / features.size());
            listener->onProgress("Computing Haar feature values", percent);
            if (listener->shouldCancel()) {
                return false;
            }
        }
    }
    return true;
}

// orders[f] = các chỉ số mẫu xếp theo giá trị feature f tăng dần.
// Thứ tự này cũng KHÔNG phụ thuộc trọng số nên sắp xếp một lần.
// computeSortedOrders: với mỗi feature f, sắp xếp các chỉ số mẫu theo giá trị tăng dần (orders[f]). Cũng chỉ làm MỘT lần, vì
// thứ tự không phụ thuộc trọng số. findBestThreshold dùng orders[f] ở mọi vòng để quét một lượt O(N).
void AdaBoost::computeSortedOrders(const std::vector<std::vector<double> >& values,
                                   std::vector<std::vector<int> >& orders) {
    orders.resize(values.size());
    for (size_t f = 0; f < values.size(); f++) {
        orders[f] = WeakClassifier::sortedOrder(values[f]);
    }
}

// ------------------------------------------------------------
// Một vòng: chọn feature tốt nhất với trọng số hiện tại
// ------------------------------------------------------------

// findBestFeature: BƯỚC 2-3 của MỘT vòng - với MỖI feature gọi WeakClassifier::findBestThreshold (ngưỡng + polarity + lỗi tốt nhất
// của feature đó theo trọng số hiện tại), rồi giữ feature có lỗi NHỎ NHẤT. Trả về chỉ số feature thắng và (qua tham chiếu) kết quả ngưỡng.
// Chi phí một vòng: O(số feature * số mẫu).
int AdaBoost::findBestFeature(const std::vector<std::vector<double> >& values,
                              const std::vector<std::vector<int> >& orders,
                              const std::vector<Label>& labels,
                              const std::vector<double>& weights,
                              ThresholdResult& bestResult) {
    int bestIndex = 0;
    bool first = true;
    for (size_t f = 0; f < values.size(); f++) {
        ThresholdResult r = WeakClassifier::findBestThreshold(values[f], orders[f], labels, weights);
        if (first || r.error < bestResult.error) {
            bestResult = r;
            bestIndex = static_cast<int>(f);
            first = false;
        }
    }
    return bestIndex;
}

// ------------------------------------------------------------
// Vòng lặp AdaBoost
// ------------------------------------------------------------

// train: VÒNG LẶP ADABOOST đầy đủ. TÓM TẮT CÁC BƯỚC:
//   Chuẩn bị:  values[f][i] và orders[f] cho mọi feature/mẫu (làm MỘT lần).
//   Bước 1:    weights = initialWeights(nhãn).
//   Mỗi vòng t = 1..rounds:
//     Bước 2-3: chuẩn hóa weights; findBestFeature chọn feature có lỗi epsilon nhỏ nhất; nếu epsilon >= 0,5 thì dừng sớm.
//     Bước 4:   alpha = ln((1 - epsilon) / epsilon) (epsilon càng nhỏ alpha càng lớn);  beta = epsilon / (1 - epsilon) < 1.
//     Bước 5:   mẫu được weak classifier đoán ĐÚNG: weights[i] *= beta (mẫu sai giữ nguyên); rồi chuẩn hóa lại.
//               (Sau bước này mẫu sai chiếm đúng 50% trọng số, nên weak classifier vừa chọn có lỗi mới = 0,5.)
//     Ghi lại:  cộng alpha * phiếu vào score từng mẫu; strong classifier tạm thời là "FACE nếu score >= 0,5 * tổng alpha";
//               tính lỗi, tỉ lệ nhận mặt, tỉ lệ nhầm nền và lưu vào RoundInfo.
//   Kết quả:   các weak classifier (đã gán alpha) và lịch sử.
// CẢ HAI ĐIỂM DỪNG: hết số vòng, hoặc không còn feature nào hơn đoán ngẫu nhiên (epsilon >= 0,5), hoặc người dùng hủy.
// VÌ SAO score tích lũy ngay trong vòng lặp: để báo cáo lỗi của strong classifier sau MỖI vòng mà không phải tính lại từ đầu.
AdaBoostResult AdaBoost::train(const TrainingSet& data, const std::vector<HaarFeature>& features,
                               ProgressListener* listener) const {
    AdaBoostResult result;
    int n = data.size();
    if (rounds < 1 || features.empty() || data.countFaces() == 0 || data.countNonFaces() == 0) {
        return result;
    }

    // Chuẩn bị (làm một lần)
    std::vector<std::vector<double> > values;
    std::vector<std::vector<int> > orders;
    if (!computeFeatureValues(data, features, values, listener)) {
        result.cancelled = true;
        return result;
    }
    if (listener != 0) {
        listener->onProgress("Sorting feature values", 30);
    }
    computeSortedOrders(values, orders);

    const std::vector<Label>& labels = data.getLabels();
    int faceCount = data.countFaces();
    int nonFaceCount = data.countNonFaces();

    // Bước 1: khởi tạo trọng số
    std::vector<double> weights = initialWeights(labels);

    std::vector<double> score(n, 0.0);   // sum(alpha_t * vote_t) của từng mẫu
    double sumAlpha = 0.0;

    for (int t = 1; t <= rounds; t++) {
        if (listener != 0) {
            listener->onProgress("AdaBoost round " + std::to_string(t) + "/" + std::to_string(rounds),
                                 35 + 65 * (t - 1) / rounds);
            if (listener->shouldCancel()) {
                result.cancelled = true;
                return result;
            }
        }

        // Bước 2-3: chuẩn hóa trọng số, chọn weak classifier tốt nhất
        normalizeWeights(weights);
        ThresholdResult best;
        int featureIndex = findBestFeature(values, orders, labels, weights, best);
        if (best.error >= 0.5 - STOP_MARGIN) {
            break;                       // không còn feature nào hơn đoán ngẫu nhiên
        }

        // Bước 4: alpha
        double error = (best.error < MIN_ERROR) ? MIN_ERROR : best.error;
        double alpha = std::log((1.0 - error) / error);
        double beta = error / (1.0 - error);
        WeakClassifier weak(features[featureIndex], best.threshold, best.polarity, alpha);

        // Bước 5: mẫu đoán đúng được nhân beta (<1), mẫu đoán sai giữ nguyên
        std::vector<int> votes(n);
        for (int i = 0; i < n; i++) {
            votes[i] = weak.voteOnValue(values[featureIndex][i]);
            bool predictedFace = (votes[i] == 1);
            bool isFace = (labels[i] == FACE);
            if (predictedFace == isFace) {
                weights[i] *= beta;
            }
        }
        normalizeWeights(weights);

        // Ghi lại: lỗi của weak classifier này với trọng số mới
        double errorAfter = 0.0;
        for (int i = 0; i < n; i++) {
            if ((votes[i] == 1) != (labels[i] == FACE)) {
                errorAfter += weights[i];
            }
        }

        // Strong classifier hiện tại (t vòng đầu): FACE nếu score >= 0.5 * sumAlpha
        sumAlpha += alpha;
        int wrong = 0, facesFound = 0, nonFacesFound = 0;
        for (int i = 0; i < n; i++) {
            score[i] += alpha * votes[i];
            bool predictedFace = (score[i] >= 0.5 * sumAlpha);
            bool isFace = (labels[i] == FACE);
            if (predictedFace != isFace) wrong++;
            if (predictedFace && isFace) facesFound++;
            if (predictedFace && !isFace) nonFacesFound++;
        }

        RoundInfo info;
        info.round = t;
        info.featureIndex = featureIndex;
        info.error = best.error;
        info.alpha = alpha;
        info.errorAfterUpdate = errorAfter;
        info.ensembleError = static_cast<double>(wrong) / n;
        info.detectionRate = static_cast<double>(facesFound) / faceCount;
        info.falsePositiveRate = static_cast<double>(nonFacesFound) / nonFaceCount;

        result.weakClassifiers.push_back(weak);
        result.history.push_back(info);
    }
    return result;
}
