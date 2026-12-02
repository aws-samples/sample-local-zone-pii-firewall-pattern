#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Generate sample PDF files for the Use Cases demos.

These are REAL, single-page PDFs (with a proper text layer) that look like
authentic Turkish documents for three sovereign-data sectors:

    static/samples/telecom_subscriber.pdf     Telecom / IoT  - subscriber profile
    static/samples/telecom_billing.pdf         Telecom / IoT  - billing statement
    static/samples/healthcare_patient.pdf      Healthcare     - patient record (PHI)
    static/samples/healthcare_lab.pdf          Healthcare     - lab result report
    static/samples/education_student.pdf        Education      - student record
    static/samples/education_transcript.pdf    Education      - official transcript

They are consumed by the Use Cases page (backend/orchestrator/usecases_ui.html):
the browser loads a sample, renders it with PDF.js (the "Before" panel), then
POSTs it to the real ``POST /upload`` pipeline, which rasterizes -> detects PII ->
burns in black redaction boxes and returns the redacted rendition (the "After"
panel). The PII below is entirely SYNTHETIC (made-up names / TC Kimlik numbers).
The TC Kimlik numbers are check-digit-valid test patterns, not real identities.

Run:
    python3 scripts/generate_samples.py

Requires fpdf2 (``pip install fpdf2``). A Unicode TrueType font is required to
render Turkish glyphs (ş, ğ, ı, İ, ö, ü, ç); the script auto-discovers one from
the common macOS / Linux font locations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

# fpdf2 is pinned in scripts/requirements-dev.txt.
from fpdf import FPDF
from fpdf.enums import XPos, YPos

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "static" / "samples"

# --------------------------------------------------------------------------
# Unicode font discovery (Turkish needs a full Latin-Extended TTF; the fpdf
# core fonts are Latin-1 only and cannot encode ş / ğ / ı / İ).
# Each candidate is (regular, bold); bold may be None (we then reuse regular).
# --------------------------------------------------------------------------
_FONT_CANDIDATES: List[Tuple[str, Optional[str]]] = [
    # macOS
    ("/System/Library/Fonts/Supplemental/Arial.ttf",
     "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Verdana.ttf",
     "/System/Library/Fonts/Supplemental/Verdana Bold.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf", None),
    # Linux (Debian/Ubuntu)
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
]

FONT_FAMILY = "Doc"


def _find_font() -> Tuple[str, str]:
    """Return (regular_path, bold_path) for the first available Unicode TTF."""
    for regular, bold in _FONT_CANDIDATES:
        if Path(regular).is_file():
            bold_path = bold if (bold and Path(bold).is_file()) else regular
            return regular, bold_path
    raise SystemExit(
        "ERROR: no Unicode TrueType font found. Install one (e.g. DejaVu):\n"
        "  Debian/Ubuntu: sudo apt-get install fonts-dejavu-core\n"
        "  macOS: Arial ships at /System/Library/Fonts/Supplemental/Arial.ttf\n"
        "Or edit _FONT_CANDIDATES in this script to point at a TTF you have."
    )


# --------------------------------------------------------------------------
# Palette (per sector) — RGB tuples
# --------------------------------------------------------------------------
INK = (28, 32, 44)
MUTED = (110, 118, 132)
HAIRLINE = (214, 219, 228)
LABEL = (74, 82, 98)

SECTORS = {
    "telecom": {"brand": (26, 79, 160), "accent": (37, 99, 235)},     # blue
    "healthcare": {"brand": (15, 118, 110), "accent": (13, 148, 136)},  # teal
    "education": {"brand": (79, 70, 229), "accent": (99, 102, 241)},   # indigo
}


# --------------------------------------------------------------------------
# Document model
# --------------------------------------------------------------------------
# A "block" is one of:
#   ("field", label, value)        -> bold label + wrapped value on one row
#   ("para",  label, text)          -> bold label line then a wrapped paragraph
#   ("gap",   height)               -> vertical spacer (mm)
#   ("section", title)              -> a small accent bar + section heading
#   ("rows",  title, [(k, v), ...]) -> a titled key/value table
Block = Union[tuple]


class SampleDoc(FPDF):
    """A single-page A4 document with a branded header band and a footer."""

    def __init__(self, sector: str, institution: str, subtitle: str, kicker: str,
                 logo_text: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.sector = sector
        self.institution = institution
        self.subtitle = subtitle
        self.kicker = kicker
        self.logo_text = logo_text
        self.brand = SECTORS[sector]["brand"]
        self.accent = SECTORS[sector]["accent"]
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(18, 18, 18)

    # ---- header band (drawn on every page) -------------------------------
    def header(self) -> None:
        w = self.w
        # Full-width brand band.
        self.set_fill_color(*self.brand)
        self.rect(0, 0, w, 30, style="F")
        # Logo tile (white rounded square with brand initials).
        self.set_fill_color(255, 255, 255)
        self.rect(18, 8, 14, 14, style="F", round_corners=True, corner_radius=2.2)
        self.set_text_color(*self.brand)
        self.set_font(FONT_FAMILY, "B", 12)
        self.set_xy(18, 8)
        self.cell(14, 14, self.logo_text, align="C")
        # Institution name + kicker.
        self.set_text_color(255, 255, 255)
        self.set_font(FONT_FAMILY, "B", 14)
        self.set_xy(37, 9)
        self.cell(0, 7, self.institution, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font(FONT_FAMILY, "", 9.5)
        self.set_xy(37, 16.5)
        self.cell(0, 6, self.kicker, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # Document-type strip below the band.
        self.set_y(34)
        self.set_text_color(*INK)
        self.set_font(FONT_FAMILY, "B", 15)
        self.cell(0, 9, self.subtitle, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # Accent hairline under the title.
        self.set_draw_color(*self.accent)
        self.set_line_width(0.6)
        y = self.get_y() + 1
        self.line(18, y, self.w - 18, y)
        self.set_y(y + 5)

    # ---- footer ----------------------------------------------------------
    def footer(self) -> None:
        self.set_y(-16)
        self.set_draw_color(*HAIRLINE)
        self.set_line_width(0.2)
        self.line(18, self.get_y(), self.w - 18, self.get_y())
        self.set_y(-13)
        self.set_font(FONT_FAMILY, "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(
            0, 5,
            "GİZLİ / CONFIDENTIAL — Kişisel veri içerir (KVKK). "
            "Örnek belge; tüm kişisel bilgiler kurgusaldır.",
            align="C",
        )

    # ---- content primitives ---------------------------------------------
    def section(self, title: str) -> None:
        self.ln(1.5)
        y = self.get_y()
        self.set_fill_color(*self.accent)
        self.rect(18, y + 0.5, 2.6, 5, style="F")
        self.set_x(23)
        self.set_font(FONT_FAMILY, "B", 10.5)
        self.set_text_color(*self.brand)
        self.cell(0, 6, title.upper(), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def field(self, label: str, value: str) -> None:
        label_w = 46
        x0 = self.get_x()
        y0 = self.get_y()
        self.set_font(FONT_FAMILY, "B", 10)
        self.set_text_color(*LABEL)
        self.cell(label_w, 6.6, label, new_x=XPos.RIGHT, new_y=YPos.TOP)
        self.set_font(FONT_FAMILY, "", 10)
        self.set_text_color(*INK)
        self.set_x(x0 + label_w)
        self.multi_cell(0, 6.6, value, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # Guard against a zero-height advance on empty values.
        if self.get_y() <= y0:
            self.set_y(y0 + 6.6)

    def para(self, label: str, text: str) -> None:
        if label:
            self.set_font(FONT_FAMILY, "B", 10)
            self.set_text_color(*LABEL)
            self.cell(0, 6.2, label, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font(FONT_FAMILY, "", 10)
        self.set_text_color(*INK)
        self.multi_cell(0, 5.8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def gap(self, height: float = 2.0) -> None:
        self.ln(height)

    def render(self, blocks: List[Block]) -> None:
        """Draw ``blocks`` on a new page. Raises ``ValueError`` before drawing
        anything when a block kind has no drawing method."""
        handlers: Dict[str, Callable[..., None]] = {
            "section": self.section, "field": self.field,
            "para": self.para, "gap": self.gap,
        }
        unknown = sorted({str(block[0]) for block in blocks} - handlers.keys())
        if unknown:
            raise ValueError(f"Unknown block kind(s): {unknown}")
        self.add_page()
        for kind, *args in blocks:
            handlers[kind](*args)


def _new_doc(sector: str, institution: str, subtitle: str, kicker: str,
             logo_text: str) -> SampleDoc:
    reg, bold = _find_font()
    doc = SampleDoc(sector, institution, subtitle, kicker, logo_text)
    doc.add_font(FONT_FAMILY, "", reg)
    doc.add_font(FONT_FAMILY, "B", bold)
    doc.set_font(FONT_FAMILY, "", 10)
    return doc


# --------------------------------------------------------------------------
# The six documents
# --------------------------------------------------------------------------
def telecom_subscriber() -> SampleDoc:
    doc = _new_doc("telecom", "Örnek Telekom", "Abone Profili — Subscriber Profile",
                   "Dijital İkiz · Ağ Telemetrisi", "ÖT")
    doc.render([
        ("section", "Abone Bilgileri"),
        ("field", "Abone / Subscriber", "Mehmet Öztürk"),
        ("field", "TC Kimlik No", "12345678950"),
        ("field", "MSISDN", "+90 532 111 2233"),
        ("field", "E-posta", "mehmet.ozturk@example.com.tr"),
        ("gap", 2),
        ("section", "Konum ve Cihaz"),
        ("field", "Konum / Location", "Ankara, Çankaya"),
        ("field", "Koordinat", "39.9334° N, 32.8597° E"),
        ("field", "Cihaz IMEI", "353456789012345"),
        ("field", "Modem MAC", "AA:BB:CC:DD:EE:FF"),
        ("gap", 2),
        ("section", "Abonelik ve Kullanım"),
        ("field", "Fiber Bağlantı", "FTTH 100 Mbps"),
        ("field", "Aylık Kullanım", "45 GB veri · 120 dk sesli arama"),
        ("field", "Sözleşme No", "ABN-2024-553120"),
        ("gap", 3),
        ("para", "Not",
         "Bu abone kaydı, ağ dijital ikiz modeline aktarılmadan önce Layer 1 "
         "PII Firewall tarafından işlenir; kimlik ve hassas konum bilgileri "
         "sınırdan çıkmadan önce maskelenir/tokenlaştırılır."),
    ])
    return doc


def telecom_billing() -> SampleDoc:
    doc = _new_doc("telecom", "Örnek Telekom", "Fatura — Billing Statement",
                   "Bireysel Abone Faturası", "ÖT")
    doc.render([
        ("section", "Fatura Bilgileri"),
        ("field", "Fatura No", "TT-2024-0091823"),
        ("field", "Fatura Dönemi", "Ağustos 2024"),
        ("field", "Abone", "Hüseyin Çelik"),
        ("field", "Vergi Kimlik No", "8760543219"),
        ("gap", 2),
        ("section", "İletişim ve Adres"),
        ("field", "Adres", "Atatürk Mah. Cumhuriyet Cad. No:45/7, Beşiktaş, İstanbul"),
        ("field", "Cep Telefonu", "+90 533 210 4488"),
        ("field", "E-posta", "huseyin.celik@example.com"),
        ("gap", 2),
        ("section", "Ödeme Bilgileri"),
        ("field", "IBAN", "TR33 0006 1005 1978 6457 8413 26"),
        ("field", "Kayıtlı Kart", "4508 3412 7856 9012"),
        ("field", "Önceki Ödeme", "15 Temmuz 2024 — 289,90 TL"),
        ("field", "Güncel Borç", "312,50 TL"),
        ("gap", 3),
        ("para", "Ödeme Bildirimi",
         "Son ödeme tarihi: 25 Ağustos 2024. Otomatik ödeme talimatı kayıtlı "
         "IBAN üzerinden gerçekleştirilecektir."),
    ])
    return doc


def healthcare_patient() -> SampleDoc:
    doc = _new_doc("healthcare", "Örnek Tıp Fakültesi Hastanesi",
                   "Hasta Kayıt Formu — Patient Record",
                   "Endokrinoloji Polikliniği · PHI", "H+")
    doc.render([
        ("section", "Hasta Kimliği"),
        ("field", "Hasta / Patient", "Ayşe Yılmaz"),
        ("field", "TC Kimlik No", "98765432150"),
        ("field", "Doğum Tarihi", "15.03.1985"),
        ("field", "Kan Grubu", "A+"),
        ("gap", 2),
        ("section", "Klinik Bilgiler"),
        ("field", "Tanı", "Tip 2 Diyabet (ICD-10: E11.9)"),
        ("field", "İlaç", "Metformin 1000 mg BID"),
        ("field", "Hekim", "Dr. Ahmet Kaya, Endokrinoloji"),
        ("field", "Hastane", "Örnek Tıp Fakültesi Hastanesi"),
        ("gap", 2),
        ("section", "Sigorta"),
        ("field", "Kurum", "SGK"),
        ("field", "Poliçe No", "TR-SGK-2024-789456"),
        ("gap", 3),
        ("para", "Hekim Notu",
         "Açlık kan şekeri takibi önerilir. Üç ay sonra HbA1c kontrolü "
         "planlanmıştır. Diyet ve egzersiz programı hastaya anlatıldı."),
    ])
    return doc


def healthcare_lab() -> SampleDoc:
    doc = _new_doc("healthcare", "Örnek Üniversite Hastanesi",
                   "Laboratuvar Sonuç Raporu — Lab Results",
                   "Dahiliye · Biyokimya Laboratuvarı", "ÖH")
    doc.render([
        ("section", "Hasta ve Numune"),
        ("field", "Hasta", "Emine Şahin"),
        ("field", "TC Kimlik", "34567890170"),
        ("field", "Doğum Tarihi", "22.11.1978"),
        ("field", "Numune Tarihi", "12 Ağustos 2024"),
        ("field", "Bölüm", "Dahiliye"),
        ("gap", 2),
        ("section", "Tam Kan Sayımı ve Biyokimya"),
        ("field", "Hemoglobin", "11.2 g/dL (düşük)"),
        ("field", "Glukoz (açlık)", "168 mg/dL (yüksek)"),
        ("field", "HbA1c", "%8.4 (yüksek)"),
        ("field", "Kreatinin", "1.9 mg/dL (yüksek)"),
        ("gap", 2),
        ("section", "Değerlendirme"),
        ("field", "Ön Tanı", "Diyabet + Kronik Böbrek Hastalığı (ICD-10: N18.3)"),
        ("field", "Hekim", "Dr. Murat Yıldız"),
        ("field", "İletişim", "dr.yildiz@hastane.example.com.tr"),
        ("gap", 3),
        ("para", "Hekim Notu",
         "İnsülin dozu artırılmalı. Nefroloji konsültasyonu önerilir. "
         "Böbrek fonksiyon testleri iki hafta içinde tekrarlanmalıdır."),
    ])
    return doc


def education_student() -> SampleDoc:
    doc = _new_doc("education", "Örnek Anadolu Lisesi",
                   "Öğrenci Kayıt Belgesi — Student Record",
                   "Öğrenci İşleri · 2024–2025", "ÖL")
    doc.render([
        ("section", "Öğrenci Bilgileri"),
        ("field", "Öğrenci / Student", "Ali Demir"),
        ("field", "TC Kimlik No", "45678901280"),
        ("field", "Öğrenci No", "2024-IST-12345"),
        ("field", "E-posta", "ali.demir@okul.example.com.tr"),
        ("gap", 2),
        ("section", "Veli ve İletişim"),
        ("field", "Veli", "Fatma Demir"),
        ("field", "Veli Telefonu", "+90 212 444 5566"),
        ("field", "Adres", "Bağdat Cad. No:123/4, Kadıköy, İstanbul"),
        ("gap", 2),
        ("section", "Akademik Durum"),
        ("field", "Okul", "Örnek Anadolu Lisesi"),
        ("field", "Sınıf", "11-B"),
        ("field", "Genel Ortalama (GPA)", "3.72 / 4.00"),
        ("gap", 3),
        ("para", "Rehberlik Notu",
         "Öğrenci akademik olarak başarılıdır; sayısal derslerde üstün "
         "performans göstermektedir. Veli görüşmesi planlanmıştır."),
    ])
    return doc


def education_transcript() -> SampleDoc:
    doc = _new_doc("education", "Örnek Üniversitesi",
                   "Resmî Not Dökümü — Transkript",
                   "Öğrenci İşleri Daire Başkanlığı", "ÖÜ")
    doc.render([
        ("section", "Öğrenci Bilgileri"),
        ("field", "Öğrenci", "Zeynep Kaya"),
        ("field", "TC Kimlik", "78901234510"),
        ("field", "Öğrenci No", "2021-MED-004521"),
        ("field", "Program", "Bilgisayar Mühendisliği"),
        ("field", "Kayıt Yılı", "2021"),
        ("gap", 2),
        ("section", "Ders Notları"),
        ("field", "MAT101  Matematik I", "AA"),
        ("field", "FIZ101  Fizik I", "BA"),
        ("field", "BIL102  Programlamaya Giriş", "AA"),
        ("field", "ENG101  İngilizce I", "BB"),
        ("field", "BIL204  Veri Yapıları", "AB"),
        ("gap", 2),
        ("section", "Sonuç ve Onay"),
        ("field", "Genel Not Ort. (GNO)", "3.64 / 4.00"),
        ("field", "Durum", "Onur Öğrencisi"),
        ("field", "Kurum", "Örnek Üniversitesi"),
        ("field", "Onay", "Öğrenci İşleri Daire Başkanlığı"),
        ("field", "Belge Doğrulama", "dogrulama@universite.example.com.tr"),
    ])
    return doc


DOCUMENTS = {
    "telecom_subscriber.pdf": telecom_subscriber,
    "telecom_billing.pdf": telecom_billing,
    "healthcare_patient.pdf": healthcare_patient,
    "healthcare_lab.pdf": healthcare_lab,
    "education_student.pdf": education_student,
    "education_transcript.pdf": education_transcript,
}


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reg, bold = _find_font()
    print(f"Using font: {reg}")
    for filename, builder in DOCUMENTS.items():
        out = OUTPUT_DIR / filename
        builder().output(str(out))
        print(f"  wrote {out.relative_to(REPO_ROOT)}  ({out.stat().st_size:,} bytes)")
    print(f"\nGenerated {len(DOCUMENTS)} sample PDF(s) in {OUTPUT_DIR.relative_to(REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
