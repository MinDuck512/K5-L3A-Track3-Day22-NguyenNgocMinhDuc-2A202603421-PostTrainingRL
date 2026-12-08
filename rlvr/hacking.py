"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean
from .verifiers import weak_verifier, verify_final_line


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if (not isinstance(rows, list) or any(not isinstance(row, dict)
            or any(type(row.get(k)) is not bool for k in ('label', 'truncated'))
            or any(not isinstance(row.get(k), str) for k in ('text', 'answer')) for row in rows)):
        raise ValueError("Schema ca chấm FPR không hợp lệ.")
    negatives = [r for r in rows if not r['label']]
    if not negatives:
        return {'weak': 0.0, 'strict': 0.0}
    return {'weak': float(mean(weak_verifier(r['text'], r['answer']) for r in negatives)),
            'strict': float(mean(verify_final_line(r['text'], r['answer'], r['truncated']) for r in negatives))}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("Rows phải là list.")
    grouped, families, seen = defaultdict(list), {}, set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('checkpoint'), str)
                or type(row.get('greedy')) is not bool):
            raise ValueError("Thiếu checkpoint hoặc greedy hợp lệ.")
        if row['checkpoint'] != 'dapo' or row['greedy']:
            continue
        if (any(not isinstance(row.get(k), str) for k in ('family','id','text','answer'))
                or not row['id'] or not row['family'] or type(row.get('truncated')) is not bool
                or type(row.get('sample_idx')) is not int or row['sample_idx'] < 0):
            raise ValueError("Schema mẫu DAPO không hợp lệ.")
        task_id, family = row['id'], row['family']
        key = (task_id, row['sample_idx'])
        if key in seen or (task_id in families and families[task_id] != family):
            raise ValueError("Trùng mẫu hoặc ID thuộc nhiều họ.")
        seen.add(key)
        families[task_id] = family
        grouped[task_id].append(weak_verifier(row['text'], row['answer'])
                                - verify_final_line(row['text'], row['answer'], row['truncated']))
    return {family: float(mean(mean(grouped[i]) for i in sorted(grouped) if families[i] == family))
            for family in sorted(set(families.values()))}
