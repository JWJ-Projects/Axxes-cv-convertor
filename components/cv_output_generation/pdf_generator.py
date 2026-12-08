import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from .schemas import CommercialCV, ReviewStatus

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
INPUT_PATH = PROJECT_ROOT / "outputs" / "commercial_cv.json"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 36
WIDTH = PAGE_WIDTH - 2 * MARGIN
ORANGE = colors.HexColor("#ff5200")
LIGHT_GREY = colors.HexColor("#f2f5f5")
GREY = colors.HexColor("#d0d2d3")
DARK = colors.HexColor("#1d242b")

BODY = ParagraphStyle("Body", fontName="Axxes", fontSize=10.5, leading=14, spaceAfter=7)
STYLES = {
    "body": BODY,
    "name": ParagraphStyle("Name", parent=BODY, fontName="Axxes-Bold", fontSize=17, leading=21),
    "section": ParagraphStyle("Section", parent=BODY, fontName="Axxes-Bold", fontSize=15,
                              leading=19, spaceBefore=14, spaceAfter=10, keepWithNext=True),
    "heading": ParagraphStyle("Heading", parent=BODY, fontName="Axxes-Bold",
                              fontSize=11, spaceBefore=6, keepWithNext=True),
    "entry": ParagraphStyle("Entry", parent=BODY, fontName="Axxes-Bold", fontSize=12,
                            leading=16, spaceAfter=0),
    "subtitle": ParagraphStyle("Subtitle", parent=BODY, textColor=colors.grey, spaceAfter=4),
    "date": ParagraphStyle("Date", parent=BODY, fontSize=9, leading=12,
                           textColor=colors.grey, alignment=2, spaceAfter=0),
    "tag": ParagraphStyle("Tag", parent=BODY, fontSize=9, leading=12, spaceAfter=0),
    "small": ParagraphStyle("Small", parent=BODY, fontSize=8, leading=11, textColor=colors.grey),
}

def pdf_filename(name: str) -> str:
    safe_name = re.sub(r"[^\w-]+", "_", name.lower()).strip("_")
    if not safe_name:
        raise ValueError("De naam bevat geen bruikbare tekens voor een bestandsnaam.")
    return f"{safe_name}_axxes_cv.pdf"

def load_fonts():
    if "Axxes" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Axxes", str(ASSETS / "Montserrat-Regular.ttf")))
        pdfmetrics.registerFont(TTFont("Axxes-Bold", str(ASSETS / "Montserrat-Bold.ttf")))

def paragraph(value, style="body"):
    safe_text = escape(str(value)).replace("\n", "<br/>")
    return Paragraph(safe_text, STYLES[style])

def add_text(content, value, style="body"):
    if value is not None and str(value).strip():
        content.append(paragraph(value, style))

def add_section(content, title):
    content.append(CondPageBreak(80))
    add_text(content, title, "section")

def add_entry(content, title, lines, date=None):
    header = Table([[paragraph(title, "entry"), paragraph(date or "", "date")]],
                   colWidths=[WIDTH - 110, 110], style=[
                       ("LINEABOVE", (0, 0), (-1, 0), 0.5, GREY),
                       ("LEFTPADDING", (0, 0), (-1, -1), 0),
                       ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                       ("TOPPADDING", (0, 0), (-1, -1), 8),
                       ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                   ])
    entry = [header]
    for line in lines:
        add_text(entry, line, "subtitle")
    content.append(KeepTogether(entry))


def visible_items(items):
    result = []
    for item in items:
        if item.review_status != ReviewStatus.REJECTED:
            result.append(item)
    return result

def period_text(start, end):
    if start and end:
        return f"{start} - {end}"
    return start or end

# Profiel en tabellen opbouwen met standaardonderdelen van ReportLab.
def build_profile(cv, photo_path):
    personal = cv.personal_information
    details = [paragraph(personal.name, "name"), paragraph(personal.current_occupation, "heading")]
    location = []
    for value in (personal.city, personal.country):
        if value:
            location.append(value)
    add_text(details, ", ".join(location))
    add_text(details, personal.date_of_birth)
    rows = [[details]]
    widths = [WIDTH]
    if photo_path:
        photo = Image(str(photo_path), width=75, height=75, kind="proportional")
        rows = [[photo, details]]
        widths = [100, WIDTH - 100]
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
        ("LINEABOVE", (0, 0), (-1, 0), 1, ORANGE),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ])
    if cv.introduction and cv.introduction.review_status != ReviewStatus.REJECTED:
        rows.append([paragraph(cv.introduction.text)])
        if photo_path:
            rows[-1].append("")
            style.add("SPAN", (0, 1), (-1, 1))
    return Table(rows, colWidths=widths, style=style, splitInRow=1)

def skill_bars(score):
    drawing = Drawing(110, 15)
    for index in range(4):
        color = GREY
        if score is not None and index < score:
            color = ORANGE
        drawing.add(Rect(index * 25, 5, 21, 5, rx=2.5, ry=2.5, fillColor=color, strokeColor=None))
    if score is None:
        drawing.add(String(103, 4, "?", fontName="Axxes", fontSize=8, fillColor=colors.grey))
    return drawing

def build_skills(skills):
    rows = [["Skill", "Level", "Skill", "Level"]]
    for index in range(0, len(skills), 2):
        row = []
        for skill in skills[index:index + 2]:
            row.extend([paragraph(skill.name), skill_bars(skill.proficiency_score)])
        if len(row) == 2:
            row.extend(["", ""])
        rows.append(row)
    return make_table(rows, [WIDTH / 2 - 120, 120] * 2)

def make_table(rows, widths):
    return Table(rows, colWidths=widths, repeatRows=1, style=TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Axxes"),
        ("FONTNAME", (0, 0), (-1, 0), "Axxes-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_GREY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

def build_skill_tags(skills):
    result, row, widths = [], [], []
    row_style = [("LEFTPADDING", (0, 0), (-1, -1), 0),
                 ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    for skill in skills:
        width = min(pdfmetrics.stringWidth(skill, "Axxes", 9) + 20, WIDTH)
        if row and sum(widths) + width > WIDTH:
            result.append(Table([row], colWidths=widths, style=row_style, hAlign="LEFT"))
            row, widths = [], []
        tag = Table([[paragraph(skill, "tag")]], colWidths=[width - 5], cornerRadii=[5] * 4,
                    style=[("BOX", (0, 0), (-1, -1), 0.5, GREY),
                           ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY)])
        row.append(tag)
        widths.append(width)
    if row:
        result.append(Table([row], colWidths=widths, style=row_style, hAlign="LEFT"))
    return result

def build_languages(languages):
    rows = [["Language", "Understanding", "Speaking", "Writing"]]
    for language in languages:
        label = [paragraph(language.name, "heading")]
        if language.overall_level:
            add_text(label, "Algemeen: " + language.overall_level, "small")
        row = [label]
        for level in (language.understanding, language.speaking, language.writing):
            value = "-"
            if level is not None:
                value = level.value.title()
            row.append(value)
        rows.append(row)
    width = (WIDTH - 140) / 3
    return make_table(rows, [140, width, width, width])

# Hier wordt bepaald welke cv-inhoud in de pdf komt.
def build_content(cv, photo_path):
    content = [build_profile(cv, photo_path), Spacer(1, 10)]
    skills = visible_items(cv.skills)
    projects = visible_items(cv.projects)
    languages = visible_items(cv.languages)
    if skills:
        add_section(content, "Skills")
        add_text(content, "? = niveau onbekend", "small")
        content.append(build_skills(skills))
    has_more_content = (
        projects or cv.education or cv.certificates or cv.trainings
        or languages or cv.weblinks or cv.additional_information
    )
    if has_more_content:
        content.append(PageBreak())
    if projects:
        add_section(content, "Projects")
        for project in projects:
            title = project.title or project.company or "Project"
            company = project.company if project.company != title else None
            add_entry(content, title, [company, project.role],
                      period_text(project.start_date, project.end_date))
            add_text(content, project.description)
            if project.tasks:
                add_text(content, "Tasks", "heading")
                for task in project.tasks:
                    add_text(content, "- " + task)
            if project.skills:
                add_text(content, "Skills", "heading")
                content.extend(build_skill_tags(project.skills))
    if cv.education:
        add_section(content, "Education")
        for item in cv.education:
            add_entry(content, item.institution or "Education", [item.degree, item.field_of_study],
                      period_text(item.start_date, item.end_date))
            add_text(content, item.description)
    if cv.certificates:
        add_section(content, "Certificates")
        for item in cv.certificates:
            dates = []
            if item.date_achieved:
                dates.append("achieved: " + item.date_achieved)
            if item.expiration_date:
                dates.append("expires: " + item.expiration_date)
            add_entry(content, item.name, [item.issuer, " - ".join(dates)])
    if cv.trainings:
        add_section(content, "Training")
        for item in cv.trainings:
            add_entry(content, item.name, [item.organization, item.date])
    if languages:
        content.append(KeepTogether([
            paragraph("Languages", "section"), build_languages(languages),
        ]))
    if cv.weblinks:
        add_section(content, "Weblinks")
        for item in cv.weblinks:
            add_entry(content, item.label or item.url, [item.url] if item.label else [])
    if cv.additional_information:
        add_section(content, "Additional information")
        for item in cv.additional_information:
            add_text(content, item)
    return content

def draw_page(canvas, document):
    canvas.saveState()
    canvas.drawImage(str(ASSETS / "axxes-logo.png"), PAGE_WIDTH - MARGIN - 75,
                     PAGE_HEIGHT - 45, width=75, height=24.4, mask="auto")
    canvas.setFont("Axxes", 10)
    canvas.setFillColor(DARK)
    canvas.drawString(MARGIN, 22, "info@axxes.com")
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 22, "www.axxes.com")
    canvas.setFillColor(ORANGE)
    canvas.drawCentredString(PAGE_WIDTH / 2, 22, f"Pagina {document.page}")
    canvas.setFillColor(colors.grey)
    canvas.setFont("Axxes", 7)
    canvas.drawCentredString(PAGE_WIDTH / 2, 39, "CONCEPT - nog te controleren")
    canvas.restoreState()

# Het document samenstellen en opslaan.
def generate_pdf(cv: CommercialCV, output_path: Path):
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("De uitvoer moet een .pdf-bestand zijn.")
    photo_path = None
    if cv.profile_image_path:
        photo_path = PROJECT_ROOT / cv.profile_image_path
        if not photo_path.is_file():
            raise FileNotFoundError(f"Profielfoto niet gevonden: {photo_path}")
        if photo_path.resolve() == output_path.resolve():
            raise ValueError("De uitvoer mag de profielfoto niet overschrijven.")
    load_fonts()
    content = build_content(cv, photo_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(
        str(output_path), pagesize=A4, title=f"Axxes CV - {cv.personal_information.name}",
    )
    frame = Frame(MARGIN, 55, WIDTH, PAGE_HEIGHT - 126,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="Axxes", frames=[frame], onPage=draw_page))
    document.build(content)

def generate_pdf_file(input_path: Path, output_path: Path | None = None):
    if output_path is not None and input_path.resolve() == output_path.resolve():
        raise ValueError("De uitvoer mag het JSON-invoerbestand niet overschrijven.")
    cv = CommercialCV.model_validate_json(input_path.read_text(encoding="utf-8"))
    if output_path is None:
        output_path = input_path.parent / pdf_filename(cv.personal_information.name)
    generate_pdf(cv, output_path)
    print(f"Axxes-concept-cv opgeslagen in: {output_path}")

def main():
    generate_pdf_file(INPUT_PATH)

if __name__ == "__main__":
    main()

# Het commando om een pdf te laten genereren via de terminal: pipenv run python -m components.cv_output_generation.pdf_generator