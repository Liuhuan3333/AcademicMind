"""
文本清洗器

对 PDF 提取的原始文本进行去噪处理：
- PDF连字符替换
- 页码/页眉页脚过滤
- 参考文献去除
- 断行合并
- 压缩多余空行
"""

import re


def remove_references(text: str) -> str:
    """
    去除论文末尾的参考文献部分。
    参考文献对问答没有价值，且会产生大量无效实体。

    参数:
        text: 原始文本
    返回:
        去除参考文献后的文本
    """
    ref_patterns = [
        r"\nReferences\n",
        r"\nBIBLIOGRAPHY\n",
        r"\nREFERENCES\n",
        r"\n参考文献\n",
    ]
    for pattern in ref_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            text = text[:match.start()]
            break
    return text


def merge_broken_lines(text: str) -> str:
    """
    合并PDF中被错误断开的行。
    判断逻辑：上一行末尾不是句子结束符（.?!:），则与下一行合并。

    参数:
        text: 清洗后的文本
    返回:
        合并断行后的文本
    """
    lines = text.split("\n")
    merged = []
    buffer = ""

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append("")
            continue

        if buffer:
            last_char = buffer.rstrip()[-1]
            if last_char in ".?!:\"'":
                merged.append(buffer)
                buffer = stripped
            else:
                buffer = buffer.rstrip() + " " + stripped
        else:
            buffer = stripped

    if buffer:
        merged.append(buffer)

    return "\n".join(merged)


def clean_text(text: str) -> str:
    """
    清洗PDF提取的文本，去除噪音。

    清洗步骤：
    1. 替换PDF连字符
    2. 逐行过滤：页码、页眉页脚、控制字符、乱码符号、全大写乱码行、超短行
    3. 去除参考文献
    4. 合并断行
    5. 压缩多余空行

    参数:
        text: 原始PDF提取文本
    返回:
        清洗后的干净文本
    """
    # 第1步：替换常见PDF连字符
    ligatures = {
        "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
        "\ufb03": "ffi", "\ufb04": "ffl",
    }
    for old, new in ligatures.items():
        text = text.replace(old, new)

    # 第2步：逐行过滤噪音
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            cleaned_lines.append("")
            continue

        # 过滤规则1：孤立页码
        if re.match(r"^\d{1,4}$", stripped):
            continue

        # 过滤规则2：arXiv编号
        if re.match(r"^arXiv:\d+\.\d+", stripped):
            continue

        # 过滤规则3：控制字符
        control_chars = sum(
            1 for char in stripped
            if 0 < ord(char) < 32 and char not in ("\t", "\n")
        )
        if control_chars > 0:
            continue

        # 过滤规则4：乱码符号
        garbled_markers = ["\u00aa", "\u00ab", "\u00bb", "\u20ac", "\u0178", "\u0153"]
        if any(marker in stripped for marker in garbled_markers):
            continue

        # 过滤规则5：全大写乱码行（仅对英文为主的行做判断）
        english_chars = sum(1 for c in stripped if c.isascii())
        if len(stripped) > 0 and english_chars / len(stripped) > 0.5:
            words = re.findall(r"[a-zA-Z]{2,}", stripped)
            if len(words) > 3:
                upper_only_words = sum(1 for word in words if word.isupper())
                if upper_only_words / len(words) > 0.6:
                    continue

        # 过滤规则6：超短行
        if len(stripped) < 3:
            continue

        cleaned_lines.append(stripped)

    # 第3步：去除参考文献
    text = "\n".join(cleaned_lines)
    text = remove_references(text)

    # 第4步：合并断行
    text = merge_broken_lines(text)

    # 第5步：压缩多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 第6步：去首尾空白
    text = text.strip()

    return text
