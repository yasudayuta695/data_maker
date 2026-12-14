import csv
import io
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import UnidentifiedImageError
from pydantic import BaseModel

from memo_to_csv import RECEIPT_COLUMNS, check_receipts, extract, normalize_rows  # .env の読み込みと HEIC 対応もここで行われる

BASE_DIR = Path(__file__).parent
MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 1ファイル 30MB まで（PDF を考慮）
ENCODINGS = {"utf-8-sig": "utf-8", "cp932": "shift_jis"}

app = FastAPI(title="メモ→CSV")
client = anthropic.Anthropic()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/extract")
def api_extract(file: UploadFile = File(...), columns: str = Form(""), mode: str = Form("memo")) -> dict:
    """画像か PDF を1つ受け取り、表データ（列・行・注意点・要確認）を返す"""
    if mode not in ("memo", "receipt"):
        raise HTTPException(400, "mode は memo か receipt を指定してください。")
    data = file.file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "ファイルが大きすぎます。30MB以下のファイルを選んでください。")

    if mode == "receipt":
        fixed = RECEIPT_COLUMNS
    else:
        fixed = [c.strip() for c in columns.split(",") if c.strip()] or None
    try:
        result = extract(client, io.BytesIO(data), fixed, mode)
    except UnidentifiedImageError:
        raise HTTPException(400, "ファイルを開けませんでした。JPEG・PNG・HEIC の写真か PDF を選んでください。")
    except anthropic.APIError as e:
        raise HTTPException(502, f"読み取りサービスでエラーが起きました: {e}")
    except RuntimeError as e:
        raise HTTPException(502, str(e))

    cols = fixed or result.get("columns") or ["内容"]
    rows = normalize_rows(result, cols)
    return {
        "columns": cols,
        "rows": rows,
        "notes": result.get("notes", ""),
        "warnings": check_receipts(rows) if mode == "receipt" else [],
    }


class CsvRequest(BaseModel):
    columns: list[str]
    rows: list[list[str]]
    encoding: str = "utf-8-sig"


@app.post("/api/csv")
def api_csv(req: CsvRequest) -> Response:
    """画面で修正した表を CSV に変換して返す（Shift_JIS にも対応するためサーバーで作る）"""
    if req.encoding not in ENCODINGS:
        raise HTTPException(400, "文字コードは utf-8-sig か cp932 を指定してください。")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(req.columns)
    writer.writerows(req.rows)
    body = buf.getvalue().encode(req.encoding, errors="replace")
    return Response(body, media_type=f"text/csv; charset={ENCODINGS[req.encoding]}")