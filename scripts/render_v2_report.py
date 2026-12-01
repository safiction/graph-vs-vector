"""Render four or six literal <!-- pagebreak --> sections; no automatic pagination.

Supported Markdown: headings, paragraphs, bullets and rectangular pipe tables.
"""
import argparse
from html import escape
import os
from pathlib import Path
import re
import tempfile
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


def render_report(source, target):
    """Render trusted narrative to a NEW PDF, rejecting empty pages and overflow."""
    pages = Path(source).read_text(encoding='utf-8').split('<!-- pagebreak -->')
    if len(pages) not in (4, 6) or any(not page.strip() for page in pages):
        raise ValueError('Report must have exactly 4 or 6 nonempty explicitly separated pages')
    target = Path(os.path.abspath(target))
    root = Path(__file__).resolve().parents[1]
    if (target.exists() or any(p.is_symlink() for p in (target, *target.parents))
            or any(target.is_relative_to(root / p) for p in ('reports/final', 'data/packages', 'data/archive'))):
        raise ValueError('Use a NEW target outside protected v1 paths; symlinks forbidden')
    pdfmetrics.registerFont(TTFont('DejaVu', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
    width, height = A4
    body = ParagraphStyle('body', fontName='DejaVu', fontSize=10, leading=14, textColor=colors.HexColor('#203047'))
    heading = ParagraphStyle('heading', parent=body, fontSize=17, leading=22, textColor=colors.HexColor('#143b5b'))
    clean = lambda text: text.replace('**', '').replace('`', '').strip()
    para = lambda text, style=body: Paragraph(escape(clean(text)), style)
    keys = []
    fd, temporary = tempfile.mkstemp(prefix='.report-', suffix='.pdf', dir=target.parent)
    os.close(fd)
    try:
        canvas = Canvas(temporary, pagesize=A4)
        for number, page in enumerate(pages, 1):
            lines, flowables, key = page.splitlines(), [], None
            while lines:
                line = lines.pop(0).strip()
                if not line:
                    continue
                if line.startswith('|') and line.endswith('|'):
                    rows = [line]
                    while lines and lines[0].strip().startswith('|'):
                        rows.append(lines.pop(0).strip())
                    cells = [[cell.strip() for cell in row[1:-1].split('|')] for row in rows]
                    if len(cells) > 1 and all(re.fullmatch(r'[-: ]+', cell) for cell in cells[1]):
                        del cells[1]
                    if not cells or any(len(row) != len(cells[0]) for row in cells):
                        raise ValueError('Pipe table must be nonempty and rectangular')
                    key = key or next((clean(cell) for row in cells for cell in row if clean(cell)), '')
                    table = Table([[para(cell) for cell in row] for row in cells], colWidths=[(width - 88) / len(cells[0])] * len(cells[0]))
                    table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f5')), ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#b8c7d4')), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
                    flowables.append(table)
                else:
                    is_heading = bool(re.match(r'^#{1,6} ', line))
                    text = re.sub(r'^#{1,6} ', '', line) if is_heading else re.sub(r'^[-*] ', '• ', line)
                    key = key or clean(text)
                    flowables.append(para(text, heading if is_heading else body))
            if not flowables or not key:
                raise ValueError('Every page must contain visible text')
            y = height - 44
            for flowable in flowables:
                w, h = flowable.wrap(width - 88, height)
                if w > width - 88 + .01 or y - h < 54:
                    raise ValueError(f'Page {number} overflow; shorten source, never truncate or shrink')
                flowable.drawOn(canvas, 44, y - h)
                y -= h + 8
            canvas.setFont('DejaVu', 8)
            canvas.setFillColor(colors.HexColor('#607489'))
            canvas.drawString(44, 28, f'GraphRAG vs Vector RAG · {number} / {len(pages)}')
            canvas.showPage()
            keys.append(key)
        canvas.save()
        reader = PdfReader(temporary)
        if len(reader.pages) != len(pages) or any(' '.join(key.split()) not in ' '.join(page.extract_text().split()) for key, page in zip(keys, reader.pages)):
            raise ValueError('Rendered PDF failed page-count/key-text verification')
        os.link(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    try:
        print(render_report(args.source, args.target))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
