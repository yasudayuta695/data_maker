import argparse
import base64
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import BinaryIO

import anthropic
from dotenv import load_dotenv
from PIL import Image, ImageOps

load_dotenv()

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MODEL = "claude-sonnet-5-5"
MAX_IMAGE_SIZE = 1568

# レシートモードの列（1枚のレシート = 1行）
RECEIPT_COLUMNS = [
    "日付", "時刻", "店名", "合計金額",
    "10%対象額", "8%対象額", "消費税10%", "消費税8%",
    "登録番号", "支払方法",
]

SAVE_TOOL = {
    "name": "save_table",
    "description": "メモやレシートから読み取った表形式のデータを保存する",
    "input_schema": {
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "列名のリスト",
            },
            "rows": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string"}},
                "description": "各行の値。列と同じ順番・同じ数にする",
            },
            "notes": {
                "type": "string",
                "description": "読み取れなかった箇所や自信のない箇所の説明（なければ空文字）",
            },
        },
        "required": ["columns", "rows", "notes"],
    },
}


# ---------- 入力ファイルの読み込み ----------

def load_source(src: Path | BinaryIO) -> dict:
    """画像または PDF を読み込み、API に渡すコンテンツブロックを返す"""
    if isinstance(src, Path):
        raw = src.read_bytes()
    else:
        raw = src.read()

    if raw[:5] == b"%PDF-":
        # PDF はそのまま渡す（API 側で各ページを画像と文字の両方で読む。スキャン PDF も可）
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.standard_b64encode(raw).decode(),
            },
        }

    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)  # スマホ写真の回転を補正
    img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.standard_b64encode(buf.getvalue()).decode(),
        },
    }


# ---------- プロンプト ----------

COMMON_RULES = (
    "- 日付は年があれば YYYY-MM-DD、年がなければ MM-DD（例: 12-03）にする\n"
    "- 時刻は HH:MM にする\n"
    "- 金額や数量は半角数字のみ（カンマ・円記号なし）にする\n"
    "- 読めない文字は推測で埋めず空欄にし、notes に書く\n"
    "- 裏写りなど、対象の紙以外の文字は読まない\n"
    "- 書かれていない情報を作らない\n"
)


def build_prompt(columns: list[str] | None, mode: str = "memo") -> str:
    if mode == "receipt":
        return (
            "これはレシート（または領収書）の写真か PDF です。1枚のレシートを1行にして表にしてください。\n"
            "複数のレシートが写っている、または PDF に複数ページある場合は、レシートごとに1行にします。\n"
            "ルール:\n"
            + COMMON_RULES +
            f"- 列は必ず次の順番で使う: {', '.join(RECEIPT_COLUMNS)}\n"
            "- 合計金額は税込の支払総額。値引き後の金額を使う\n"
            "- 10%対象額・8%対象額は、レシートに「10%対象」「8%対象」と書かれた金額（税込のことが多い）をそのまま書く\n"
            "- 消費税10%・消費税8%は、レシートに書かれた税額。書かれていなければ空欄（自分で計算しない）\n"
            "- 登録番号は T から始まる13桁の番号（インボイスの登録番号）。T を含めて書く\n"
            "- 支払方法は「現金」「クレジット」「電子マネー」「QR決済」など、書かれている内容から判断する\n"
            "- 品目の明細は表に入れない\n"
            "結果は必ず save_table ツールを呼び出して返してください。文章での説明は不要です。"
        )

    base = (
        "この画像（または PDF）はメモ書きです。書かれている内容を表形式のデータに変換してください。\n"
        "PDF に複数ページある場合は、すべてのページの内容を1つの表にまとめます。\n"
        "ルール:\n"
        "- 1つの項目（1件のデータ）を1行にする\n"
        "- メモに見出しがあれば、それを列名に使う\n"
        + COMMON_RULES +
        "- 数字以外の記号（X、✓、－など）は書かれたとおりに残す\n"
        "- 取り消し線で消された項目も行に含め、列を自分で決める場合は「備考」列に「取り消し線あり」と書く\n"
    )
    if columns:
        base += f"- 列は必ず次の順番で使う: {', '.join(columns)}\n"
    else:
        base += "- 内容に合った分かりやすい日本語の列名を自分で決める\n"
    return base + "結果は必ず save_table ツールを呼び出して返してください。文章での説明は不要です。"


# ---------- 読み取り ----------

def extract(client: anthropic.Anthropic, src: Path | BinaryIO, columns: list[str] | None,
            mode: str = "memo") -> dict:
    block = load_source(src)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=8192,
        tools=[SAVE_TOOL],
        tool_choice={"type": "auto"},
        messages=[
            {
                "role": "user",
                "content": [block, {"type": "text", "text": build_prompt(columns, mode)}],
            }
        ],
    )
    # 1) ツールで返ってきた場合
    for b in resp.content:
        if b.type == "tool_use" and b.name == "save_table":
            return b.input
    # 2) 文章の中に JSON で返ってきた場合の予備処理
    text = "".join(b.text for b in resp.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise RuntimeError(f"モデルから表データが返ってきませんでした: {text[:200]}")


def normalize_rows(result: dict, columns: list[str]) -> list[list[str]]:
    """列数がずれた行を、列名に合わせて揃える"""
    got_cols = result.get("columns") or columns
    index = {name: i for i, name in enumerate(got_cols)}
    rows = []
    for row in result.get("rows", []):
        row = [str(v) if v is not None else "" for v in row]
        if got_cols == columns:
            fixed = (row + [""] * len(columns))[: len(columns)]
        else:  # モデルが列の順番を変えた場合は名前で対応づける
            fixed = [row[index[c]] if c in index and index[c] < len(row) else "" for c in columns]
        rows.append(fixed)
    return rows


# ---------- レシートのチェック ----------

def _num(value: str) -> int | None:
    digits = re.sub(r"[^\d-]", "", value or "")
    return int(digits) if re.fullmatch(r"-?\d+", digits) else None


def check_receipts(rows: list[list[str]]) -> list[str]:
    """レシートの行に、人が確認したほうがいい点がないか調べる"""
    col = {name: i for i, name in enumerate(RECEIPT_COLUMNS)}
    warnings = []
    for n, row in enumerate(rows, start=1):
        label = f"{n}行目（{row[col['店名']] or '店名なし'}）"
        total = _num(row[col["合計金額"]])
        t10, t8 = _num(row[col["10%対象額"]]), _num(row[col["8%対象額"]])

        if total is None:
            warnings.append(f"{label}：合計金額が読み取れていません")
        elif (t10 is not None or t8 is not None) and (t10 or 0) + (t8 or 0) != total:
            # 対象額が税抜表示のレシートもあるので、税額を足して合うかも確認する
            tax = (_num(row[col["消費税10%"]]) or 0) + (_num(row[col["消費税8%"]]) or 0)
            if (t10 or 0) + (t8 or 0) + tax != total:
                warnings.append(f"{label}：10%対象額と8%対象額の合計が、合計金額と合いません")

        reg = row[col["登録番号"]].strip()
        if reg and not re.fullmatch(r"T\d{13}", reg):
            warnings.append(f"{label}：登録番号の形式が T＋13桁 ではありません（{reg}）")

        if not row[col["日付"]].strip():
            warnings.append(f"{label}：日付が読み取れていません")
    return warnings


# ---------- コマンドライン ----------

def write_csv(out: Path, header: list[str], rows: list[list[str]], encoding: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding=encoding, errors="replace") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="メモ書きやレシートの写真・PDF を CSV に変換します")
    parser.add_argument("images", nargs="+", type=Path, help="画像または PDF ファイル（複数可）")
    parser.add_argument("-o", "--out", type=Path, default=Path("output.csv"),
                        help="出力する CSV ファイル（--separate のときはフォルダ）")
    parser.add_argument("--mode", choices=["memo", "receipt"], default="memo",
                        help="memo: メモ（列は自動か --columns）、receipt: レシート（列は固定）")
    parser.add_argument("--columns", help='列名をカンマ区切りで指定（例: "日付,品名,金額"）。memo のときだけ有効')
    parser.add_argument("--encoding", default="utf-8-sig",
                        help="文字コード。既定は UTF-8(BOM付き)。Shift_JIS は cp932")
    parser.add_argument("--no-source", action="store_true", help="元ファイル名の列を付けない")
    parser.add_argument("--separate", action="store_true",
                        help="ファイルごとに列を決めて、別々の CSV に保存する")
    args = parser.parse_args()

    if args.mode == "receipt":
        fixed_columns = RECEIPT_COLUMNS
    else:
        fixed_columns = [c.strip() for c in args.columns.split(",")] if args.columns else None
    columns = fixed_columns
    client = anthropic.Anthropic()

    all_rows: list[list[str]] = []
    for path in args.images:
        if not path.exists():
            print(f"見つかりません: {path}", file=sys.stderr)
            continue
        print(f"読み取り中: {path.name} ...", file=sys.stderr)
        ask_columns = fixed_columns if args.separate else columns
        try:
            result = extract(client, path, ask_columns, args.mode)
        except Exception as e:
            print(f"  失敗しました: {e}", file=sys.stderr)
            continue
        cols = ask_columns or result.get("columns") or ["内容"]
        rows = normalize_rows(result, cols)

        if args.separate:
            out = args.out / f"{path.stem}.csv"
            write_csv(out, cols, rows, args.encoding)
            print(f"  {len(rows)} 行 → {out}", file=sys.stderr)
        else:
            if columns is None:
                columns = cols
            all_rows.extend([[path.name] + r for r in rows] if not args.no_source else rows)
            print(f"  {len(rows)} 行", file=sys.stderr)
        if result.get("notes"):
            print(f"  メモ: {result['notes']}", file=sys.stderr)
        if args.mode == "receipt":
            for w in check_receipts(rows):
                print(f"  要確認: {w}", file=sys.stderr)

    if args.separate:
        return 0
    if columns is None:
        print("読み取れたファイルがありませんでした", file=sys.stderr)
        return 1

    header = columns if args.no_source else ["ファイル名"] + columns
    write_csv(args.out, header, all_rows, args.encoding)
    print(f"保存しました: {args.out}（{len(all_rows)} 行）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())