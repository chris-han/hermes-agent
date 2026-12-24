# Independently specified non-user Word + PNG fixture; no platform access.
from pathlib import Path
from docx import Document
from docx.shared import Inches
from PIL import Image,ImageDraw
p=Path(__file__).parent
image=Image.new("RGB",(240,120),"white")
d=ImageDraw.Draw(image)
d.rectangle((10,20,68,100),fill="#1f3f70")
d.rectangle((86,20,145,100),fill="#4b8550")
d.rectangle((161,20,228,100),fill="#bb792d")
d.line((10,60,228,60),fill="white",width=3)
image.save(p/"fixture-diagram.png")
doc=Document()
doc.add_paragraph("可验证的文章",style="Title")
doc.add_heading("从证据出发",level=1)
doc.add_paragraph("先验证事实，再作判断。")
table=doc.add_table(rows=2,cols=2)
for i,row in enumerate((("证据","结论"),("原文","待复核"))):
    for j,value in enumerate(row):table.cell(i,j).text=value
doc.add_picture(str(p/"fixture-diagram.png"),width=Inches(3))
doc.add_heading("持续复核",level=1)
doc.add_paragraph("结尾必须完整。")
doc.save(p/"fixture-real-word.docx")
