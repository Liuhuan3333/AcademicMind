"""
测试PDF解析功能
验证PyMuPDF能正确读取论文内容
"""

import fitz  # PyMuPDF

def parse_pdf(pdf_path):
    """
    解析单个PDF文件，提取全部文本
    
    参数:
        pdf_path: PDF文件的路径
    返回:
        提取的纯文本内容（字符串）
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    
    for page_num in range(doc.page_count):
        page = doc[page_num]
        full_text += page.get_text()
    
    doc.close()
    return full_text


if __name__ == "__main__":
    # 测试解析第一篇论文
    pdf_path = "data/papers/attention is all you need.pdf"
    
    text = parse_pdf(pdf_path)
    
    print(f"解析文件: {pdf_path}")
    print(f"总字符数: {len(text)}")
    print(f"前300个字符:\n{text[:300]}")