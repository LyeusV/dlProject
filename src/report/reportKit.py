"""Reusable Word report builder: cover, numbered captions, cross references, citations, code listings, PDF export."""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAVY, BLUE = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x74, 0xB5)
WIDTH = 16.0  # text width in cm


def element(parent, tag, **attributes):
    node = OxmlElement(tag)
    for name, value in attributes.items():
        node.set(qn("w:" + name), str(value))
    parent.append(node)
    return node


class Report:
    """Text may use {fig:key}, {tab:key} and {cite:a,b}; numbers are assigned in order of definition or first citation."""

    def __init__(self, header, references):
        self.doc, self.items = Document(), []
        self.references, self.cited, self.numbers = references, [], {}
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.5)
        section.top_margin = section.bottom_margin = Cm(2.3)
        section.different_first_page_header_footer = True
        self._styles()
        head = section.header.paragraphs[0]
        head.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        head.add_run(header).font.size = Pt(9)
        foot = section.footer.paragraphs[0]
        foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(foot, "PAGE")

    def _styles(self):
        styles = self.doc.styles
        def setup(name, font, size, before, after, color=None, bold=None, line=1.0, keep=False):
            style = styles[name] if name in [s.name for s in styles] else styles.add_style(name, 1)
            style.font.name, style.font.size = font, Pt(size)
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            for key in list(fonts.attrib):
                if "Theme" in key:
                    del fonts.attrib[key]
            for key in ("ascii", "hAnsi", "eastAsia", "cs"):
                fonts.set(qn("w:" + key), font)
            if color is not None: style.font.color.rgb = color
            if bold is not None: style.font.bold = bold
            style.font.italic = False
            form = style.paragraph_format
            form.space_before, form.space_after, form.line_spacing, form.keep_with_next = Pt(before), Pt(after), line, keep
            return style
        setup("Normal", "Arial", 10.5, 0, 7, line=1.25)
        language = element(styles["Normal"].element.get_or_add_rPr(), "w:lang", val="tr-TR")
        setup("Heading 1", "Calibri", 18, 0, 10, NAVY, True, keep=True).paragraph_format.page_break_before = True
        setup("Heading 2", "Calibri", 14, 14, 6, BLUE, True, keep=True)
        setup("Heading 3", "Calibri", 12, 10, 4, NAVY, True, keep=True)
        setup("Caption", "Arial", 9, 4, 4, RGBColor(0x33, 0x33, 0x33), False)
        setup("TableText", "Arial", 9, 1.5, 1.5)
        for level in (1, 2, 3):
            setup(f"TOC {level}", "Arial", 10, 0, 1.5).paragraph_format.left_indent = Cm(.5 * (level - 1))
        code = setup("Code", "Consolas", 7.5, 0, 0)
        element(code.element.get_or_add_pPr(), "w:shd", val="clear", color="auto", fill="F5F7F9")

    def _field(self, paragraph, instruction, placeholder="1"):
        run = paragraph.add_run()
        for kind in ("begin", None, "separate", "text", "end"):
            if kind is None:
                node = element(run._r, "w:instrText"); node.set(qn("xml:space"), "preserve"); node.text = instruction
            elif kind == "text":
                element(run._r, "w:t").text = placeholder
            else:
                element(run._r, "w:fldChar", fldCharType=kind)

    def _numbered(self, kind, key):
        count = sum(1 for k in self.numbers if k[0] == kind) + 1
        assert (kind, key) not in self.numbers, key
        self.numbers[kind, key] = count

    # Content is queued so that references can point forward.
    def h1(self, text): self.items.append(("heading", text, 1))
    def h2(self, text): self.items.append(("heading", text, 2))
    def h3(self, text): self.items.append(("heading", text, 3))
    def p(self, *texts): self.items += [("text", text) for text in texts]

    def figure(self, key, path, caption, width=WIDTH):
        self._numbered("fig", key)
        self.items.append(("figure", key, path, caption, width))

    def table(self, key, caption, header, rows, widths, numeric=(), shade=None):
        self._numbered("tab", key)
        assert all(len(row) == len(header) for row in rows), key
        self.items.append(("table", key, caption, header, rows, widths, numeric, shade))

    def code(self, path, title):
        self.items.append(("code", path, title))

    def resolve(self, text):
        def cite(match):
            numbers = []
            for key in match[1].split(","):
                assert key in self.references, key
                if key not in self.cited: self.cited.append(key)
                numbers.append(self.cited.index(key) + 1)
            return "[" + ", ".join(map(str, sorted(numbers))) + "]"
        text = re.sub(r"\{(fig|tab):(\w+)\}", lambda m: f"{'Şekil' if m[1] == 'fig' else 'Tablo'} {self.numbers[m[1], m[2]]}", text)
        return re.sub(r"\{cite:([\w,]+)\}", cite, text)

    def cover(self, logo, lines, title, topic, details):
        doc = self.doc
        def centered(text, size, color=NAVY, bold=True, before=0, after=2):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before, paragraph.paragraph_format.space_after = Pt(before), Pt(after)
            run = paragraph.add_run(text)
            run.font.name, run.font.size, run.font.bold, run.font.color.rgb = "Calibri", Pt(size), bold, color
            return paragraph
        centered("", 10, before=18).add_run().add_picture(str(logo), width=Cm(5))
        for i, line in enumerate(lines): centered(line, 14, before=18 if not i else 0)
        centered(title, 22, before=54, after=16)
        centered(topic, 14, BLUE, False, after=54)
        table = doc.add_table(0, 2); table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for name, value in details:
            cells = table.add_row().cells
            for cell, text, bold, width in zip(cells, (name, value), (True, False), (6, 9)):
                cell.width = Cm(width); paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(4)
                if bold: paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run = paragraph.add_run(text); run.font.bold = bold; run.font.size = Pt(11)
        heading = centered("İÇİNDEKİLER", 18, after=10)
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT; heading.paragraph_format.page_break_before = True
        self._field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "")

    def _caption(self, text, keep):
        paragraph = self.doc.add_paragraph(text, "Caption")
        paragraph.paragraph_format.keep_with_next = keep
        paragraph.paragraph_format.space_after = Pt(4 if keep else 12)

    def _table(self, key, caption, header, rows, widths, numeric, shade):
        self._caption(f"Tablo {self.numbers['tab', key]}. {caption}", True)
        table = self.doc.add_table(0, len(header), style="Table Grid")
        table.alignment, table.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        scale = WIDTH / sum(widths)
        for r, row in enumerate([header, *rows]):
            line = table.add_row(); properties = line._tr.get_or_add_trPr()
            element(properties, "w:cantSplit")
            if not r: element(properties, "w:tblHeader")
            for c, (cell, value) in enumerate(zip(line.cells, row)):
                cell.width = Cm(widths[c] * scale)
                filled = shade and r and value == shade
                paragraph = cell.paragraphs[0]; paragraph.style = "TableText"
                run = paragraph.add_run("" if filled else self.resolve(str(value))); run.font.bold = not r
                if c in numeric: paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if len(rows) < 12 and r < len(rows): paragraph.paragraph_format.keep_with_next = True
                if not r or filled:
                    element(cell._tc.get_or_add_tcPr(), "w:shd", val="clear", color="auto", fill="2E74B5" if filled else "DCE6F1")
        for column, width in zip(table.columns, widths): column.width = Cm(width * scale)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def save(self, path, properties):
        for kind, *data in self.items:
            if kind == "heading":
                self.doc.add_heading(data[0], data[1])
            elif kind == "text":
                paragraph = self.doc.add_paragraph(self.resolve(data[0]))
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            elif kind == "figure":
                key, image, caption, width = data
                paragraph = self.doc.add_paragraph(); paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.keep_with_next, paragraph.paragraph_format.line_spacing = True, 1.0
                shape = paragraph.add_run().add_picture(str(image), width=Cm(width))
                shape._inline.docPr.set("descr", caption)
                self._caption(f"Şekil {self.numbers['fig', key]}. {caption}", False)
                self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif kind == "table":
                self._table(*data)
            else:
                self.doc.add_heading(data[1], 3)
                for line in Path(data[0]).read_text(encoding="utf-8-sig").rstrip().splitlines():
                    self.doc.add_paragraph(line, "Code")
        self.doc.add_heading("Kaynakça", 1)
        for i, key in enumerate(self.cited, 1):
            paragraph = self.doc.add_paragraph(f"[{i}]\t{self.references[key]}")
            form = paragraph.paragraph_format
            form.left_indent, form.first_line_indent = Cm(1), Cm(-1)
            form.tab_stops.add_tab_stop(Cm(1))
        unused = set(self.references) - set(self.cited)
        assert not unused, f"Uncited references: {unused}"
        for name, value in properties.items(): setattr(self.doc.core_properties, name, value)
        self.doc.save(path)


def finish(path, pdf=False):
    """Refresh the table of contents and optionally export a PDF through an own, hidden Word instance (Windows)."""
    script = ("$w=New-Object -ComObject Word.Application;$w.Visible=$false;$w.DisplayAlerts=0;try{"
              f"$d=$w.Documents.Open('{path.resolve()}');$d.TablesOfContents|%{{$_.Update()}};$d.Save();"
              + (f"$d.ExportAsFixedFormat('{path.with_suffix('.pdf').resolve()}',17,$false,0,0,1,1,0,$true,$true,1);" if pdf else "") + "$d.Close(0)}finally{$w.Quit()}")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, timeout=300)
