"""
PDF 解析器

使用 PyMuPDF 提取论文全文文本
"""

import fitz  # PyMuPDF


def parse_pdf(pdf_path: str) -> str:
    """
    解析单个PDF文件，提取全部文本

    参数:
        pdf_path: PDF文件的路径
    返回:
        提取的纯文本内容
    """
    doc = fitz.open(pdf_path)
    full_text = ""

    for page_num in range(doc.page_count):
        page = doc[page_num]
        full_text += page.get_text()

    doc.close()
    return full_text
