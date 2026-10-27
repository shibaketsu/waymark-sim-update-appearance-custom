from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, white
from pypdf import PdfReader

output = Path('output/pdf')
pdf_path = output / 'VLA_ResidualSAC_評価結果表.pdf'
pdfmetrics.registerFont(TTFont('Japanese', '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'))
pdfmetrics.registerFont(TTFont('Numeric', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('NumericBold', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
rows = [
    ('成功率', '78%', '90%', 2),
    ('平均SPL', '0.491', '0.656', 2),
    ('タイムアウト', '22回', '10回', 2),
    ('接触したエピソード', '21回', '7回', 2),
    ('移動が阻まれたステップ数', '1,389', '5,629', 1),
    ('全ステップに占める移動阻害率', '2.89%', '18.84%', 1),
    ('平均走行距離', '43.40 m', '24.11 m', 0),
    ('平均シミュレーション時間', '96.00秒', '59.76秒', 0),
]
width, height = 1160, 508
xs = [16, 536, 806, 1144]
blue = HexColor('#0017C1')
black = HexColor('#202124')
pdf = canvas.Canvas(str(pdf_path), pagesize=(width, height))
pdf.setTitle('VLA単体とVLA＋Residual SACの評価結果')
pdf.setFillColor(white)
pdf.rect(0, 0, width, height, stroke=0, fill=1)

def write_cell(text, column, top, row_height, size=27, emphasized=False,
               header=False):
    segments = []
    for character in text:
        font = ('NumericBold' if emphasized else 'Numeric') if ord(character) < 128 else 'Japanese'
        if segments and segments[-1][0] == font:
            segments[-1] = (font, segments[-1][1] + character)
        else:
            segments.append((font, character))
    text_width = sum(pdfmetrics.stringWidth(value, font, size) for font, value in segments)
    available = xs[column + 1] - xs[column]
    assert text_width <= available - 35, text
    left = xs[column] + 24 if column == 0 else xs[column] + (available - text_width) / 2
    baseline = height - top - row_height / 2 - size * 0.35
    pdf.setFillColor(white if header else blue if emphasized else black)
    for font, value in segments:
        pdf.setFont(font, size)
        pdf.drawString(left, baseline, value)
        left += pdfmetrics.stringWidth(value, font, size)

pdf.setFillColor(blue)
pdf.rect(16, height - 64, 1128, 52, stroke=0, fill=1)
for column, label in enumerate(('指標', 'VLA単体', 'VLA＋Residual SAC')):
    write_cell(label, column, 12, 52, size=26, header=True)
for index, row in enumerate(rows):
    top = 64 + index * 54
    if index % 2 == 0:
        pdf.setFillColor(HexColor('#F0F2F7'))
        pdf.rect(16, height - top - 54, 1128, 54, stroke=0, fill=1)
    for column, label in enumerate(row[:3]):
        write_cell(label, column, top, 54, size=26 if column == 0 else 28,
                   emphasized=(column == row[3] and column > 0))
    pdf.setStrokeColor(HexColor('#D6DBE6'))
    pdf.setLineWidth(0.6)
    pdf.line(16, height - top - 54, 1144, height - top - 54)
pdf.showPage()
pdf.save()
reader = PdfReader(pdf_path)
assert len(reader.pages) == 1
text = reader.pages[0].extract_text()
for row in rows:
    for value in row[:3]:
        assert "".join(value.split()) in "".join(text.split()), value
print(pdf_path.resolve())
