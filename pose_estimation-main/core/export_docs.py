from docx import Document
from docx.shared import Pt, RGBColor
import re
import os

def md_to_docx(md_path, docx_path):
    doc = Document()
    doc.styles['Normal'].font.name = '宋体'
    doc.styles['Normal'].font.size = Pt(12)

    with open(md_path, encoding='utf-8') as f:
        lines = f.readlines()

    in_code = False
    code_lines = []
    cur_table = None

    for line in lines:
        line = line.rstrip()

        if line.startswith('```'):
            if not in_code:
                in_code = True
                code_lines = []
            else:
                in_code = False
                p = doc.add_paragraph()
                run = p.add_run('\n'.join(code_lines))
                run.font.name = 'Courier New'
                run.font.size = Pt(9)
                p.paragraph_format.left_indent = Pt(24)
                cur_table = None
            continue

        if in_code:
            code_lines.append(line)
            continue

        if line.startswith('#### '):
            doc.add_heading(line[5:], level=4); cur_table = None
        elif line.startswith('### '):
            doc.add_heading(line[4:], level=3); cur_table = None
        elif line.startswith('## '):
            doc.add_heading(line[3:], level=2); cur_table = None
        elif line.startswith('# '):
            doc.add_heading(line[2:], level=1); cur_table = None
        elif line.startswith('---'):
            doc.add_paragraph(); cur_table = None
        elif line.startswith('|'):
            if re.match(r'^\|[-| :]+\|$', line):
                continue
            cells = [c.strip() for c in line.strip('|').split('|')]
            if cur_table is None:
                cur_table = doc.add_table(rows=0, cols=len(cells))
                cur_table.style = 'Table Grid'
            row = cur_table.add_row()
            for j, txt in enumerate(cells):
                if j < len(row.cells):
                    row.cells[j].text = txt
        else:
            cur_table = None
            p = doc.add_paragraph()
            parts = re.split(r'(\*\*.*?\*\*|`.*?`)', line)
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    run = p.add_run(part[2:-2]); run.bold = True
                elif part.startswith('`') and part.endswith('`'):
                    run = p.add_run(part[1:-1]); run.font.name = 'Courier New'
                else:
                    p.add_run(part)

    doc.save(docx_path)
    print(f'生成成功：{docx_path}')

base = os.path.dirname(os.path.abspath(__file__))
md_to_docx(os.path.join(base, '代码修改说明.md'), os.path.join(base, '代码修改说明.docx'))
md_to_docx(os.path.join(base, '创新点说明.md'),   os.path.join(base, '创新点说明.docx'))
md_to_docx(os.path.join(base, '项目进度日志.md'), os.path.join(base, '项目进度日志.docx'))
md_to_docx(os.path.join(base, '论文大纲.md'),       os.path.join(base, '论文大纲.docx'))
md_to_docx(os.path.join(base, '答辩问题总结归纳.md'), os.path.join(base, '答辩问题总结归纳.docx'))
