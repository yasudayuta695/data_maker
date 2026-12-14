import argparse
import base64
import csv
import io
import sys
from pathlib import Path

import anthropic
from PIL import Image, ImageOps
from dotenv import load_dotenv
load_dotenv()

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MODEL = "claude-sonnet-5-5"
MAX_IMAGE_SIZE = 1568

SAVE_TOOL = {
    "name": "save_table",
    "description": "メモから読み取った表形式のデータを保存する",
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

def load_image(path: Path) -> tuple[str, str]:
    """画像を読み込み、向きを補正・縮小して base64(JPEG) で返す"""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # スマホ写真の回転を補正
    img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode(), "image/jpeg"


def build_prompt(columns: list[str] | None) -> str:
    base = (
        "この画像はメモ書きです。書かれている内容を表形式のデータに変換してください。\n"
        "ルール:\n"
        "- 1つの項目（1件のデータ）を1行にする\n"
        "- メモに見出しがあれば、それを列名に使う\n"
        "- 日付は年があれば YYYY-MM-DD、年がなければ MM-DD（例: 12-03）にする\n"
        "- 時刻は HH:MM にする\n"
        "- 金額や数量は半角数字のみ（カンマ・円記号なし）にする\n"
        "- 数字以外の記号（X、✓、－など）は書かれたとおりに残す\n"
        "- 取り消し線で消された項目も行に含め、列を自分で決める場合は「備考」列に「取り消し線あり」と書く\n"
        "- 読めない文字は推測で埋めず空欄にし、notes に書く\n"
        "- 裏写りなど、メモ本体ではない文字は読まない\n"
        "- メモにない情報を作らない\n"
    )
    if columns:
        base += f"- 列は必ず次の順番で使う: {', '.join(columns)}\n"
    else:
        base += "- 内容に合った分かりやすい日本語の列名を自分で決める\n"
    return base + "結果は必ず save_table ツールを呼び出して返してください。文章での説明は不要です。"


def extract(client: anthropic.Anthropic, path: Path, columns: list[str] | None) -> dict:
    data, media_type = load_image(path)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        tools=[SAVE_TOOL],
        tool_choice={"type": "auto"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": data},
                    },
                    {"type": "text", "text": build_prompt(columns)},
                ],
            }
        ],
    )
    # 1) ツールで返ってきた場合
    for block in resp.content:
        if block.type == "tool_use" and block.name == "save_table":
            return block.input
    # 2) 文章の中にJSONで返ってきた場合の予備処理
    import json, re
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

def write_csv(out: Path, header: list[str], rows: list[list[str]], encoding: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding=encoding, errors="replace") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def main() -> int:
    parser = argparse.ArgumentParser(description="メモ書きの写真を CSV に変換します")
    parser.add_argument("images", nargs="+", type=Path, help="メモの画像ファイル（複数可）")
    parser.add_argument("-o", "--out", type=Path, default=Path("output.csv"),
                        help="出力する CSV ファイル（--separate のときはフォルダ）")
    parser.add_argument("--columns", help='列名をカンマ区切りで指定（例: "日付,品名,金額"）')
    parser.add_argument("--encoding", default="utf-8-sig",
                        help="文字コード。既定は UTF-8(BOM付き)。Shift_JIS は cp932")
    parser.add_argument("--no-source", action="store_true", help="元ファイル名の列を付けない")
    parser.add_argument("--separate", action="store_true",
                        help="画像ごとに列を決めて、別々の CSV に保存する")
    args = parser.parse_args()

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
            result = extract(client, path, ask_columns)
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
            if not args.no_source:
                rows = [[path.name] + r for r in rows]
            all_rows.extend(rows)
            print(f"  {len(rows)} 行", file=sys.stderr)
        if result.get("notes"):
            print(f"  メモ: {result['notes']}", file=sys.stderr)

    if args.separate:
        return 0
    if columns is None:
        print("読み取れた画像がありませんでした", file=sys.stderr)
        return 1

    header = columns if args.no_source else ["ファイル名"] + columns
    write_csv(args.out, header, all_rows, args.encoding)
    print(f"保存しました: {args.out}（{len(all_rows)} 行）", file=sys.stderr)
    return 0

if __name__ == "__main__":
    sys.exit(main())