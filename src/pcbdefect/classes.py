"""Bảng lớp thống nhất cho các bộ dữ liệu PCB.

DSPCBSD/ và PCB/ đánh số theo DsPCBSD+ (9 lớp, ID 0-8); HRIPCB/ đánh số theo
bảng 6 lớp riêng. Hai bảng KHÔNG trùng nhau, nên phải ánh xạ trước khi gộp.
"""

CLASSES = [
    "short",
    "spur",
    "spurious_copper",
    "open_circuit",
    "mouse_bite",
    "hole_breakout",
    "conductor_scratch",
    "conductor_foreign_object",
    "base_foreign_object",
    "missing_hole",
]

CLASSES_VI = [
    "Chập mạch",
    "Gai đồng",
    "Đồng dư",
    "Đứt mạch",
    "Mẻ cạnh mạch",
    "Lệch lỗ khoan",
    "Xước đường mạch",
    "Dị vật trên mạch",
    "Dị vật trên nền",
    "Thiếu lỗ",
]

# DsPCBSD+ giữ nguyên ID.
DSPCBSD_TO_UNIFIED = {i: i for i in range(9)}

# HRIPCB: missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper
HRIPCB_TO_UNIFIED = {0: 9, 1: 4, 2: 3, 3: 0, 4: 1, 5: 2}
