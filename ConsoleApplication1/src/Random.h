#ifndef RANDOM_H
#define RANDOM_H

// ============================================================
// Random.h - Bộ sinh số ngẫu nhiên đơn giản (LCG)
//
// Tự viết thay vì dùng rand() để kết quả GIỐNG HỆT NHAU trên mọi máy và mọi
// trình biên dịch (huấn luyện lại với cùng seed cho cùng một model).
// ============================================================

// GIẢI THÍCH CHI TIẾT - class Random (bộ sinh số ngẫu nhiên tự viết)
// THUẬT TOÁN: "đồng dư tuyến tính" (LCG). Mỗi lần gọi: state = state * 1664525 + 1013904223.
//   state là unsigned int 32 bit nên phép nhân/cộng tự "tràn" về khoảng 0..2^32-1 (tương đương lấy dư cho 2^32).
// CHẠY NHƯ THẾ NÀO: cùng seed (hạt giống ban đầu) thì dãy số sinh ra GIỐNG HỆT NHAU, trên mọi máy.
// VÌ SAO TỰ VIẾT mà không dùng rand():
//   - rand() cho kết quả khác nhau giữa các trình biên dịch/hệ điều hành, nên huấn luyện lại không ra cùng model.
//   - Cần "tái lập được": cùng dữ liệu + cùng seed = cùng model.txt (bài test kiểm tra điều này).
// LƯU Ý: chỉ dùng để xáo trộn/chọn mẫu, KHÔNG dùng cho mục đích bảo mật.
class Random {
private:
    unsigned int state;

public:
    explicit Random(unsigned int seed = 12345) : state(seed) {}

    // Số nguyên trong [0, n). n phải trong khoảng 1..65536.
    // nextInt(n): trả về số nguyên trong [0, n). Chạy: cập nhật state bằng công thức LCG, dịch phải 16 bit, rồi lấy dư cho n.
    // VÌ SAO dịch phải 16 bit: các bit THẤP của LCG kém ngẫu nhiên (chu kỳ ngắn), các bit CAO tốt hơn.
    // GIỚI HẠN: sau khi dịch chỉ còn 16 bit nên n phải nằm trong 1..65536 (đủ cho mọi chỗ dùng trong project).
    int nextInt(int n) {
        state = state * 1664525u + 1013904223u;
        return static_cast<int>((state >> 16) % static_cast<unsigned int>(n));
    }
};

#endif
