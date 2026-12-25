"""Typeset the Markdown manuscript with ReportLab. Run from the project root."""
from pathlib import Path
import re
from functools import lru_cache
from io import BytesIO
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
for alias,name in [("Body","georgia"),("Bold","georgiab"),("Label","calibri"),("Head","calibrib")]:
    pdfmetrics.registerFont(TTFont(alias,"C:/Windows/Fonts/"+name+".ttf"))
pdfmetrics.registerFontFamily("Body",normal="Body",bold="Bold")
INK="#142f42"
TEAL="#006d65"
MUTED="#405b69"
W,H = 612,792
L = 58
A = W-2*L


def para(c,y,t,font,size,lead,color,space=7):
    t = re.sub(r"\*\*(.*?)\*\*",r"<b>\1</b>",t)
    t = re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)",r'<link href="\2" color="#006d65"><u>\1</u></link>',t)
    t = t.replace("α_c b_c","α<sub>c</sub> b<sub>c</sub>")
    p = Paragraph(t,ParagraphStyle("paper",fontName=font,fontSize=size,leading=lead,textColor=HexColor(color)))
    _,h=p.wrap(A,750)
    if c:
        p.drawOn(c,L,y-h)
    return y-h-space


@lru_cache(None)
def equation(expr):
    buf = BytesIO()
    math_to_image("$"+expr+"$",buf,prop=FontProperties(size=13,math_fontfamily="stix"),
                  dpi=360,format="png",color=INK)
    buf.seek(0)
    return ImageReader(buf)


def page(c,src,scale):
    y=731
    for index,t in enumerate(src.strip().split("\n\n")):
        t=t.strip()
        if t.startswith("# "):
            y=para(c,y,t[2:],"Head",26,28,INK,6)
        elif index == 1 and src.strip().startswith("# "):
            y=para(c,y,t,"Label",13,15,MUTED,10)
        elif t.startswith("## "):
            y=para(c,y-1,t[3:],"Head",18,21,TEAL,9)
        elif t.startswith("### "):
            y=para(c,y-4,t[4:],"Head",13.5,16,TEAL,5)
        elif t.startswith("!["):
            f=ROOT/t.split("](")[1][:-1]
            im=ImageReader(str(f))
            w,h=im.getSize()
            h=A*h/w*scale
            if c:
                c.drawImage(im,(W-A*scale)/2,y-h,A*scale,h)
            y-=h+4
        elif t.startswith("$$"):
            im=equation(t[2:-2].strip())
            w,h=im.getSize()
            factor=min(.2*scale,(A-12)/w)
            w,h=w*factor,h*factor
            if c:
                c.drawImage(im,(W-w)/2,y-h-3,w,h,mask="auto")
            y-=h+13
        elif t.startswith("|"):
            data = [[x.strip() for x in r.strip("|").split("|")] for r in t.splitlines() if not r.startswith("|---")]
            n=len(data[0])
            widths=[max(pdfmetrics.stringWidth(r[i],"Head" if j==0 else "Label",10.5)
                        for j,r in enumerate(data))+15 for i in range(n)]
            widths=[v*A/sum(widths) for v in widths]
            styles=[("FONTNAME",(0,0),(-1,-1),"Label"),("FONTNAME",(0,0),(-1,0),"Head"),
                    ("FONTSIZE",(0,0),(-1,-1),10.5),("LEADING",(0,0),(-1,-1),12),
                    ("TEXTCOLOR",(0,0),(-1,-1),HexColor(INK)),("TEXTCOLOR",(0,0),(-1,0),HexColor("#ffffff")),
                    ("BACKGROUND",(0,0),(-1,0),HexColor(INK)),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#eef4f4"),HexColor("#ffffff")]),
                    ("LINEBELOW",(0,-1),(-1,-1),.6,HexColor(TEAL))]
            if n>3:
                styles.append(("ALIGN",(1,0),(-1,-1),"RIGHT"))
            tab=Table(data,colWidths=widths,style=TableStyle(styles))
            _,h=tab.wrap(A,750)
            if c:
                tab.drawOn(c,L,y-h)
            y-=h+11
        elif t.startswith("*") and t.endswith("*"):
            y=para(c,y,t[1:-1],"Label",10.1,12.3,MUTED,9)
        elif t.startswith("["):
            y=para(c,y,t,"Label",10,12,MUTED,5)
        else:
            y=para(c,y,t,"Body",10.65*scale,14.55*scale,INK,8)
    return y


def build():
    pages=(ROOT/"PAPER.md").read_text(encoding="utf-8-sig").split("<!-- page -->")
    c=Canvas(str(ROOT/"PAPER.pdf"),pagesize=(W,H),invariant=1)
    c.setTitle(pages[0].splitlines()[0][2:])
    c.setAuthor(pages[0].strip().split("\n\n")[1].strip())
    for i,src in enumerate(pages,1):
        c.bookmarkPage(str(i))
        c.addOutlineEntry(src.strip().splitlines()[0].lstrip("# "),str(i))
        c.setFillColor(HexColor(TEAL))
        c.setFont("Head",9.5)
        c.drawString(L,755,"LEARNING TO TEACH     /     VISUAL RECOGNITION")
        c.setFillColor(HexColor(MUTED))
        c.setFont("Label",9.5)
        c.drawRightString(W-L,755,"Research draft     ·     25 December 2026")
        c.setStrokeColor(HexColor("#b8ccca"))
        c.line(L,746,W-L,746)
        c.line(L,46,W-L,46)
        c.drawString(L,30,"Bias scaling and exposure normalization in frozen classifiers")
        c.drawRightString(W-L,30,f"{i}    /    {len(pages)}")
        scale=1.
        while page(None,src,scale)<52:
            scale-=.005
        y=page(c,src,scale)
        print(i,round(scale,3),round(y))
        c.showPage()
    c.save()


if __name__=="__main__":
    build()
