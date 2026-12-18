// TỔNG QUAN FILE WeakClassifier.cpp: cài đặt weak classifier (xem ý tưởng ở WeakClassifier.h).
// THỨ TỰ: constructor/getter -> normalize (chuẩn hóa) -> bỏ phiếu -> sắp xếp chỉ số -> TÌM NGƯỠNG TỐT NHẤT -> lưu/đọc một dòng.
#include "WeakClassifier.h"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <string>

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

WeakClassifier::WeakClassifier()
    : feature(), threshold(0.0), polarity(1), alpha(0.0) {
}

WeakClassifier::WeakClassifier(const HaarFeature& feature_, double threshold_,
                               int polarity_, double alpha_)
    : feature(feature_), threshold(threshold_), polarity(polarity_), alpha(alpha_) {
}

// ------------------------------------------------------------
// Thông tin
// ------------------------------------------------------------

const HaarFeature& WeakClassifier::getFeature() const { return feature; }
double WeakClassifier::getThreshold() const { return threshold; }
int WeakClassifier::getPolarity() const { return polarity; }
double WeakClassifier::getAlpha() const { return alpha; }
void WeakClassifier::setAlpha(double newAlpha) { alpha = newAlpha; }

// ------------------------------------------------------------
// Dự đoán
// ------------------------------------------------------------

// Chuẩn hóa độ sáng: chia giá trị thô cho độ lệch chuẩn của cửa sổ.
// Cửa sổ gần như phẳng (sigma < 1) được coi như sigma = 1 để không chia cho 0.
// normalize: CHUẨN HÓA ĐỘ SÁNG = chia giá trị feature thô cho sigma của cửa sổ.
// VÌ SAO CẦN: cùng một khuôn mặt chụp sáng hay tối, nhạt hay đậm cho giá trị thô khác nhau, trong khi ngưỡng chỉ có một.
//   - Cộng một hằng số vào mọi pixel (sáng lên) KHÔNG đổi giá trị feature (diện tích trắng = hệ số * diện tích đen nên phần
//     cộng thêm triệt tiêu).
//   - Nhân mọi pixel với k (đổi tương phản) nhân cả giá trị feature lẫn sigma lên k lần, chia ra thì k mất đi.
//   (Bài test kiểm chứng: cửa sổ A và B = A/2 + 20 cho cùng giá trị chuẩn hóa ở cả 5.509 feature.)
// BIÊN: sigma < 1 được coi là 1 để không chia cho 0 (cửa sổ gần như phẳng). Hàm static vì lúc HUẤN LUYỆN cũng gọi
//   đúng hàm này; dùng chung một công thức cho huấn luyện và nhận diện là điều bắt buộc để hai bên khớp nhau.
double WeakClassifier::normalize(long long rawValue, double sigma) {
    const double MIN_SIGMA = 1.0;
    if (sigma < MIN_SIGMA) {
        sigma = MIN_SIGMA;
    }
    return static_cast<double>(rawValue) / sigma;
}

double WeakClassifier::featureValue(const IntegralImage& ii, int offsetX, int offsetY,
                                    double sigma) const {
    return normalize(feature.compute(ii, offsetX, offsetY), sigma);
}

// polarity * value < polarity * threshold  ->  mặt
//   polarity = +1:  value <  threshold
//   polarity = -1:  value >  threshold
// voteOnValue: QUY TẮC BỎ PHIẾU.  phiếu = 1 (mặt) nếu  polarity * v < polarity * threshold,  ngược lại 0.
//   polarity = +1: mặt khi v NHỎ hơn ngưỡng.   polarity = -1: mặt khi v LỚN hơn ngưỡng (nhân -1 đảo chiều bất đẳng thức).
// VÌ SAO CẦN polarity: có feature mà khuôn mặt cho giá trị thấp, có feature khuôn mặt cho giá trị cao; polarity cho phép dùng
//   MỘT công thức cho cả hai trường hợp. (Repo gốc nhân đôi danh sách feature bằng bản đổi dấu để đạt cùng hiệu quả.)
// VÍ DỤ: v = 576, ngưỡng 300, polarity -1: -576 < -300 đúng nên phiếu = 1.
int WeakClassifier::voteOnValue(double normalizedValue) const {
    if (polarity * normalizedValue < polarity * threshold) {
        return 1;
    }
    return 0;
}

// predict: bỏ phiếu cho một cửa sổ = voteOnValue( featureValue(...) ). Chuỗi chạy: tính giá trị thô của feature từ Integral Image
//   -> chia sigma -> so với ngưỡng theo polarity -> 0 hoặc 1. Được StrongClassifier gọi cho từng weak classifier của tầng.
int WeakClassifier::predict(const IntegralImage& ii, int offsetX, int offsetY,
                            double sigma) const {
    return voteOnValue(featureValue(ii, offsetX, offsetY, sigma));
}

// explain: làm ĐÚNG như predict nhưng ghi lại mọi bước trung gian vào WeakTrace (giá trị thô, sigma, giá trị chuẩn hóa, phiếu...).
// VÌ SAO không viết riêng một bản "để trình diễn": khi bảo vệ, những con số hiện trên màn hình là kết quả của CHÍNH code
//   nhận diện, không phải bản diễn tập.
WeakTrace WeakClassifier::explain(const IntegralImage& ii, int offsetX, int offsetY,
                                  double sigma) const {
    WeakTrace trace;
    trace.feature = feature;
    trace.rawValue = feature.compute(ii, offsetX, offsetY);
    trace.sigma = sigma;
    trace.featureValue = normalize(trace.rawValue, sigma);
    trace.threshold = threshold;
    trace.polarity = polarity;
    trace.vote = voteOnValue(trace.featureValue);
    trace.alpha = alpha;
    return trace;
}

// ------------------------------------------------------------
// Sắp xếp chỉ số theo giá trị tăng dần
// (hàm so sánh nhỏ viết ngay tại chỗ: so sánh values[a] với values[b])
// stable_sort giữ nguyên thứ tự của các mẫu có giá trị bằng nhau.
// ------------------------------------------------------------
// sortedOrder: trả về thứ tự các CHỈ SỐ mẫu sao cho giá trị tăng dần (không đổi vị trí mảng giá trị, chỉ trả danh sách chỉ số).
// CÁCH CHẠY: tạo danh sách 0, 1, 2, ... rồi stable_sort theo giá trị tương ứng (hàm so sánh một dòng viết ngay tại chỗ).
// VÌ SAO trả chỉ số thay vì sắp xếp mảng: nhãn và trọng số của mẫu vẫn nằm đúng chỗ cũ; findBestThreshold chỉ cần biết
//   "mẫu thứ k theo thứ tự giá trị là mẫu nào". Dùng stable_sort để các mẫu bằng nhau giữ nguyên thứ tự (kết quả ổn định).
// VÌ SAO làm MỘT lần cho cả quá trình AdaBoost: thứ tự không phụ thuộc trọng số (chỉ phụ thuộc giá trị feature).
std::vector<int> WeakClassifier::sortedOrder(const std::vector<double>& values) {
    std::vector<int> order(values.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = static_cast<int>(i);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&values](int a, int b) { return values[a] < values[b]; });
    return order;
}

// ------------------------------------------------------------
// Tìm ngưỡng tốt nhất bằng MỘT lượt quét qua các mẫu đã sắp xếp.
//
// Đặt ngưỡng ở giữa hai mẫu liền kề (sau khi sắp xếp). Gọi "bên trái" là các
// mẫu có giá trị nhỏ hơn ngưỡng, "bên phải" là các mẫu còn lại:
//
//   polarity = +1 (bên trái đoán là mặt):
//       sai = (NON_FACE bên trái) + (FACE bên phải)
//   polarity = -1 (bên phải đoán là mặt):
//       sai = (FACE bên trái) + (NON_FACE bên phải)
//
// Khi quét, ta cộng dồn trọng số FACE / NON_FACE của bên trái, còn bên phải
// suy ra bằng (tổng - bên trái). Nhờ vậy tính được lỗi của MỌI ngưỡng chỉ với
// một vòng lặp, không cần thử từng ngưỡng.
// ------------------------------------------------------------
// findBestThreshold: TÌM NGƯỠNG VÀ POLARITY làm TỔNG TRỌNG SỐ LỖI nhỏ nhất, bằng MỘT lượt quét O(N) (sau khi đã sắp xếp).
// CÁCH CHẠY:
//   1) totalFace / totalNon = tổng trọng số của mọi mẫu mặt / mọi mẫu nền.
//   2) Quét k từ -1 đến n-1 (k = -1: ngưỡng nhỏ hơn mọi giá trị, bên trái rỗng). Mỗi bước cộng mẫu thứ k vào "bên trái"
//      (faceLeft / nonLeft = tổng trọng số mẫu mặt / nền đã ở bên trái ngưỡng).
//   3) Chỉ xét tách giữa hai giá trị KHÁC nhau (hai mẫu bằng nhau không thể nằm hai phía ngưỡng).
//   4) Lỗi tại ngưỡng đó:
//         polarity +1 (bên trái đoán là mặt):  errorPlus  = nonLeft  + (totalFace - faceLeft)
//         polarity -1 (bên phải đoán là mặt):  errorMinus = faceLeft + (totalNon  - nonLeft)
//      Bên phải suy ra bằng (tổng - bên trái) nên KHÔNG cần quét lại.
//   5) Giữ ngưỡng có lỗi nhỏ nhất; ngưỡng đặt ở GIỮA hai giá trị liền kề (hai đầu: lệch 1 đơn vị).
// VÌ SAO nhanh: thử từng ngưỡng sẽ tốn O(N^2); cộng dồn cho kết quả mọi ngưỡng trong O(N).
// VÍ DỤ: giá trị 1..6, nhãn M M N M N N (M = mặt), trọng số đều 1/6: ngưỡng 2,5 và 4,5 đều cho lỗi 1/6.
//   Nếu mẫu 4 (là mặt) nặng 0,5 thì ngưỡng tốt nhất đổi thành 4,5 (lỗi 0,1) - đó là cách trọng số của AdaBoost "kéo" ngưỡng.
ThresholdResult WeakClassifier::findBestThreshold(const std::vector<double>& values,
                                                  const std::vector<int>& order,
                                                  const std::vector<Label>& labels,
                                                  const std::vector<double>& weights) {
    ThresholdResult best;
    best.threshold = 0.0;
    best.polarity = 1;
    best.error = std::numeric_limits<double>::max();

    int n = static_cast<int>(order.size());
    if (n == 0) {
        best.error = 0.0;
        return best;
    }

    // Tổng trọng số của mọi mẫu FACE và mọi mẫu NON_FACE.
    double totalFace = 0.0;
    double totalNon = 0.0;
    for (int i = 0; i < n; i++) {
        if (labels[i] == FACE) {
            totalFace += weights[i];
        } else {
            totalNon += weights[i];
        }
    }

    double faceLeft = 0.0;      // tổng trọng số FACE ở bên trái ngưỡng
    double nonLeft = 0.0;       // tổng trọng số NON_FACE ở bên trái ngưỡng

    // k = -1: ngưỡng nhỏ hơn mọi giá trị (bên trái rỗng). k = 0..n-1: bên trái
    // gồm các mẫu order[0..k]. Chỉ được tách giữa hai giá trị KHÁC nhau.
    for (int k = -1; k < n; k++) {
        if (k >= 0) {
            int index = order[k];
            if (labels[index] == FACE) {
                faceLeft += weights[index];
            } else {
                nonLeft += weights[index];
            }
            bool isLast = (k == n - 1);
            if (!isLast && values[order[k]] == values[order[k + 1]]) {
                continue;       // hai mẫu bằng nhau không thể nằm hai phía ngưỡng
            }
        }

        double errorPlus = nonLeft + (totalFace - faceLeft);    // polarity = +1
        double errorMinus = faceLeft + (totalNon - nonLeft);    // polarity = -1
        int polarityHere = (errorPlus <= errorMinus) ? 1 : -1;
        double errorHere = (polarityHere == 1) ? errorPlus : errorMinus;

        if (errorHere < best.error) {
            best.error = errorHere;
            best.polarity = polarityHere;
            if (k == -1) {
                best.threshold = values[order[0]] - 1.0;
            } else if (k == n - 1) {
                best.threshold = values[order[n - 1]] + 1.0;
            } else {
                best.threshold = (values[order[k]] + values[order[k + 1]]) / 2.0;
            }
        }
    }
    return best;
}

// ------------------------------------------------------------
// Lưu / đọc một dòng:  TYPE t X x Y y W w H h THR thr POL p ALPHA a
// ------------------------------------------------------------

// save: ghi weak classifier thành MỘT dòng văn bản:  TYPE t X x Y y W w H h THR ngưỡng POL polarity ALPHA alpha.
// VÌ SAO văn bản: mở bằng Notepad xem được, dễ kiểm tra. VÌ SAO max_digits10 (17 chữ số): để đọc lại ra ĐÚNG TỪNG BIT
//   số thực, nhờ đó model sau khi lưu/nạp cho kết quả y hệt model gốc.
void WeakClassifier::save(std::ostream& out) const {
    std::streamsize oldPrecision = out.precision();
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "TYPE " << static_cast<int>(feature.getType())
        << " X " << feature.getX() << " Y " << feature.getY()
        << " W " << feature.getW() << " H " << feature.getH()
        << " THR " << threshold << " POL " << polarity
        << " ALPHA " << alpha << "\n";
    out.precision(oldPrecision);
}

// load: đọc lại một dòng do save() ghi. Trả false nếu sai định dạng hoặc sai giá trị (loại feature ngoài 0..4,
//   polarity khác +1/-1, kích thước <= 0).
// CÁCH CHẠY AN TOÀN: đọc vào các biến TẠM trước, kiểm tra hết rồi mới gán vào đối tượng. Nhờ vậy file hỏng KHÔNG làm
//   đối tượng hiện tại bị hỏng nửa chừng (đối tượng giữ nguyên khi load thất bại).
bool WeakClassifier::load(std::istream& in) {
    std::string kType, kX, kY, kW, kH, kThr, kPol, kAlpha;
    int typeNumber, fx, fy, fw, fh, pol;
    double thr, alp;

    in >> kType >> typeNumber >> kX >> fx >> kY >> fy >> kW >> fw >> kH >> fh
       >> kThr >> thr >> kPol >> pol >> kAlpha >> alp;

    bool formatOk = !in.fail() && kType == "TYPE" && kX == "X" && kY == "Y" &&
                    kW == "W" && kH == "H" && kThr == "THR" && kPol == "POL" &&
                    kAlpha == "ALPHA";
    bool valueOk = typeNumber >= 0 && typeNumber <= 4 && (pol == 1 || pol == -1) &&
                   fw > 0 && fh > 0;
    if (!formatOk || !valueOk) {
        return false;
    }

    feature = HaarFeature(static_cast<HaarType>(typeNumber), fx, fy, fw, fh);
    threshold = thr;
    polarity = pol;
    alpha = alp;
    return true;
}
