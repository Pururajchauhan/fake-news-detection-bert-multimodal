#!/usr/bin/env python3
"""Generate Fake-News-Detection-Hinglish-Explanation.pdf (Hinglish version)."""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Fake-News-Detection-Hinglish-Explanation.pdf")
NAVY = colors.HexColor("#0f172a")
TEAL = colors.HexColor("#0f766e")
LIGHT = colors.HexColor("#f1f5f9")

styles = getSampleStyleSheet()
title_style = ParagraphStyle("Title2", parent=styles["Title"], textColor=NAVY, fontSize=29, leading=35)
subtitle_style = ParagraphStyle("Sub", parent=styles["Normal"], alignment=TA_CENTER, fontSize=14, leading=20, textColor=TEAL)
h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=NAVY, fontSize=18, spaceBefore=16, spaceAfter=8)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=TEAL, fontSize=14, spaceBefore=12, spaceAfter=6)
body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11.5, leading=17, spaceAfter=7)
bullet = ParagraphStyle("Bullet", parent=body, leftIndent=16, bulletIndent=6, spaceAfter=4)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(15 * mm, 12 * mm, "Fake News Detection - Hinglish Explanation - Pururaj Chauhan")
    canvas.drawRightString(A4[0] - 15 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def p(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(item, bullet, bulletText="-") for item in items]


def table(rows, widths):
    data = [[Paragraph(f"<b>{cell}</b>" if i == 0 else cell, body) for cell in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


story = []

# Title page
story += [Spacer(1, 45 * mm),
          p("Fake News Detection", title_style),
          p("BERT ke saath - Hinglish Explanation", subtitle_style),
          Spacer(1, 10 * mm),
          p("Pururaj Chauhan", subtitle_style),
          p("Ye PDF isliye banayi gayi hai taaki tum project ko khud asaan bhasha me samajh sako "
            "aur interview me bina atke explain kar sako.", body),
          Spacer(1, 8 * mm),
          p("<b>Live app:</b> https://fake-news-detection-pururaj.streamlit.app", body),
          p("<b>GitHub:</b> https://github.com/Pururajchauhan/fake-news-detection-bert-multimodal", body),
          PageBreak()]

# 1
story += [p("1. Project kya hai?", h1),
          p("Bro, simple shabdon me - ye ek website hai jahan tum koi bhi news daalo, aur ye bata degi ki "
            "news <b>REAL hai ya FAKE</b>, kitne confidence ke saath. News sirf text me nahi, "
            "<b>photo, video, awaaz (voice) aur news ke link</b> se bhi de sakte ho. "
            "Andar ek BERT naam ka AI model hai jo news ko padh kar faisla karta hai."),
          p("2. Problem kya hai?", h1),
          p("Aajkal WhatsApp, Telegram aur social media par fake news aag ki tarah failti hai. "
            "Koi bhi message forward ho jata hai, aur aam aadmi ko pata hi nahi chalta ki ye sach hai ya jhooth. "
            "Isi problem ko solve karne ke liye ye project banaya hai - taaki koi bhi banda news share karne se pehle "
            "ek baar check kar le."),
          p("3. Features - isme kya-kya hai?", h1)]
story += bullets([
    "<b>Text tab:</b> news likho ya paste karo, result milega.",
    "<b>News URL tab:</b> kisi news article ka link daalo, system khud article ka text nikaal kar check karega.",
    "<b>Image tab:</b> news ki photo ya screenshot upload karo, photo ke andar likha text nikaal kar check hoga.",
    "<b>Video tab:</b> video upload karo, uski awaaz aur screen par likha text dono nikaal kar check hoga.",
    "<b>Voice tab:</b> mic se bolo ya audio file upload karo, awaaz ko text me badal kar check hoga.",
    "<b>Result:</b> REAL ya FAKE ka bada sa card, confidence percentage, aur probability bars.",
    "<b>Source verification:</b> news ko web par search karke batata hai ki ye khabar bharosemand sources par mili ya nahi, link ke saath.",
    "<b>Model comparison:</b> BERT ke saath ek simple TF-IDF model ka result bhi dikhta hai, taaki pata chale BERT kyun better hai.",
    "<b>Hindi/Hinglish support:</b> Hindi news bhi chalti hai, pehle English me translate hokar check hoti hai.",
    "<b>Report download:</b> har check ki PDF report download kar sakte ho.",
    "<b>History aur sample news:</b> purane checks ki list aur try karne ke liye taiyaar examples.",
])

# Workflow
story += [p("4. Poora workflow - step by step", h1),
          p("Chalo, ek news ka safar samjho, shuru se ant tak:")]
story += bullets([
    "<b>Step 1 - Input:</b> user news deta hai - text, link, photo, video ya awaaz, jo bhi ho.",
    "<b>Step 2 - Text nikalna:</b> har input ko pehle text me badla jata hai. Photo se OCR, awaaz se transcription, video se dono, link se article ka text.",
    "<b>Step 3 - Hindi check:</b> agar text Hindi/Hinglish hai to pehle English me translate hota hai, kyunki BERT model English par trained hai.",
    "<b>Step 4 - BERT ka faisla:</b> text BERT model ke paas jata hai. Model use padhta hai aur do number deta hai - REAL hone ki probability aur FAKE hone ki probability.",
    "<b>Step 5 - Result:</b> jiski probability zyada, wahi jawab. Saath me confidence percentage aur bars dikhte hain.",
    "<b>Step 6 - Source verification:</b> wahi news web par search hoti hai. Bharosemand sources par mili to unke naam aur link, nahi mili to chetaavni.",
    "<b>Step 7 - Comparison aur report:</b> TF-IDF model ka result side me dikhta hai, aur chaaho to poori report download kar lo.",
])
story += [p("5. BERT kya hai? Simple shabdon me", h1),
          p("BERT Google ka banaya hua ek AI model hai jo bhasha samajhta hai. Samjho ye ek aisa student hai jisne "
            "croron kitabein aur articles padhe hain, isliye use shabdon ka matlab aur unka aapas ka rishta samajh aata hai. "
            "Jab hum ise fake aur real news ke hazaron examples dikha kar train karte hain (ise <b>fine-tuning</b> kehte hain), "
            "to ye seekh jata hai ki fake news likhne ka andaaz kaisa hota hai - zyada chillana, 'BREAKING', "
            "'share karo warna delete ho jayega' type ki bhasha - aur real news ka andaaz kaisa hota hai - shaant, "
            "tathyon wali, source ke saath."),
          p("Ek important baat hamesha yaad rakho: <b>BERT sach-jhooth ki jaanch nahi karta, wo likhne ke pattern ko dekh kar "
            "andaaza lagata hai.</b> Isliye app me saaf likha hai ki ye ek prediction hai, pakki fact-check nahi. "
            "Interview me ye baat bolna tumhe samajhdar dikhayega."),
          p("6. Kaun sa model use hua hai?", h1),
          p("Model ka naam hai <b>ahmednawaz8813/BERT_Fine_Tuned</b> - ye Hugging Face par maujood ek fine-tuned "
            "bert-base-uncased model hai, jo balanced real/fake news dataset par trained hai. "
            "Iske author ko README aur app me credit diya gaya hai - ye model humne khud train nahi kiya, "
            "aur ye baat chhupayi nahi gayi hai."),
          p("<b>Label mapping:</b> model do number deta hai - <b>0 matlab FAKE, 1 matlab REAL</b>. "
            "Ye mapping model card se li gayi aur asal examples par test karke confirm ki gayi hai. "
            "Interview me ye zaroor batana, kyunki label ulta ho jaye to poora result ulta ho jata hai - "
            "shuruaat me hamare saath ek dusre model par yahi dikkat aayi thi, phir 6 models test karke ye wala chuna gaya jo 10/10 examples par sahi nikla."),
          p("Apna model train karne ke liye project me <b>train.py</b> bhi hai - apna data (text aur label wali CSV file) do, "
            "aur bert-base-uncased ko khud fine-tune kar lo.")]

# Inputs
story += [p("7. Har input kaise kaam karta hai?", h1),
          p("Text input", h2),
          p("Sabse seedha raasta. Text saaf hota hai, BERT ke tokenizer se chhote tukdon (tokens) me tutta hai, "
            "model ke andar jata hai, aur softmax se REAL/FAKE ki probability nikalti hai."),
          p("Image input - OCR", h2),
          p("Photo upload hoti hai, phir <b>Tesseract OCR</b> photo ke andar likhe shabdon ko padh kar text bana deta hai. "
            "OCR matlab Optical Character Recognition - tasveer se akshar pehchanna. Phir wahi text BERT ke paas jata hai. "
            "Photo saaf ho to text sahi nikalta hai, dhundli photo par galti ho sakti hai."),
          p("Voice input - transcription", h2),
          p("Mic se bolo ya audio file do. <b>faster-whisper</b> naam ka model awaaz sun kar use text me badal deta hai - "
            "ise transcription kehte hain. Phir text BERT se check hota hai. Pehli baar whisper model download hota hai, "
            "isliye pehla check thoda time leta hai."),
          p("Video input", h2),
          p("Video sabse bada kaam hai. <b>ffmpeg</b> video se awaaz alag karta hai, whisper use text banata hai. "
            "Saath me <b>OpenCV</b> video ke kuch frames (tasveerein) nikalta hai aur OCR un par likha text padhta hai. "
            "Dono text mila kar BERT ko diye jate hain. Isse wo news bhi pakdi jati hai jo sirf screen par likhi ho ya sirf boli gayi ho."),
          p("News URL input", h2),
          p("Link daalo to system us page ko kholta hai, <b>BeautifulSoup</b> se article ka asal text nikalta hai "
            "(menu, ads waghera hata kar), aur use check karta hai. Kuch websites bahar se padhne nahi deti, "
            "wahan saaf error message aata hai, app crash nahi hoti.")]

# Verification etc
story += [p("8. Source verification - news ki asal pehchan", h1),
          p("Sirf model ka jawab kaafi nahi hota, isliye har check ke baad system news ko web par search karta hai. "
            "Search ke chaar tareeke hain - pehle <b>Google News</b>, phir <b>Bing News</b>, phir DuckDuckGo ke do raaste. "
            "Ek block ho jaye to dusra chal jata hai. Jo sources milte hain, unke naam, link aur bharose ka hint dikhta hai."),
          p("Example se samjho: ISRO Chandrayaan-3 wali real news par Reuters, The Hindu, Al Jazeera ki coverage mili. "
            "Chaand hara hone wali fake news par koi bharosemand source nahi mila, to app ne chetaavni di - "
            "'koi matching coverage nahi mili, savdhan raho'. Ye bhi yaad rakho: ye ek cross-check hint hai, saboot nahi."),
          p("9. TF-IDF comparison kyun hai?", h1),
          p("TF-IDF ek purana aur simple tareeka hai - ye sirf shabdon ki ginti dekhta hai, matlab nahi samajhta. "
            "Project me ek chhota TF-IDF + Logistic Regression model bhi hai jo BERT ke saath-saath apna jawab deta hai. "
            "Isse saaf dikhta hai ki BERT kyun better hai - BERT poora vaakya samajhta hai, TF-IDF sirf shabd ginata hai. "
            "Interview me teacher ko ye comparison bohot pasand aata hai."),
          p("10. Hindi support kaise kaam karta hai?", h1),
          p("WhatsApp par fake news zyada Hindi me failti hai, isliye Hindi support zaroori tha. System pehle pehchanta hai "
            "ki text Hindi (Devanagari) ya Hinglish hai, phir use English me translate karke BERT ko deta hai, "
            "kyunki model English par trained hai. Asal text aur translated text dono dikhte hain. "
            "Sach ye hai ki translation ki quality par result nirbhar karta hai - ye limitation PDF aur README me saaf likhi hai.")]

# Tech stack
story += [p("11. Tech stack - kya-kya use hua", h1),
          table([
              ["Cheez", "Kaam"],
              ["Python", "Poori project ki bhasha"],
              ["Streamlit", "Website/app ka chehra, Streamlit Cloud par free deploy"],
              ["BERT (Hugging Face Transformers)", "News REAL/FAKE ka faisla"],
              ["Tesseract OCR", "Photo aur video frames se text nikalna"],
              ["faster-whisper", "Awaaz ko text me badalna"],
              ["ffmpeg + OpenCV", "Video se awaaz aur frames nikalna"],
              ["BeautifulSoup + requests", "News link se article nikalna"],
              ["scikit-learn (TF-IDF)", "Comparison wala simple model"],
              ["Google News / Bing News RSS", "Source verification search"],
              ["ReportLab", "PDF report banana"],
          ], [55 * mm, 115 * mm]),
          p("12. Folder structure - kaun si file kya karti hai", h1),
          table([
              ["File / Folder", "Kaam"],
              ["app.py", "Streamlit app - saare tabs aur screen"],
              ["src/classifier.py", "BERT model load karna aur prediction"],
              ["src/ocr.py", "Photo se text nikalna"],
              ["src/transcribe.py", "Awaaz ko text banana"],
              ["src/video.py", "Video se awaaz + frames"],
              ["src/url_extract.py", "Link se article nikalna"],
              ["src/verify.py", "Source verification search"],
              ["src/baseline.py", "TF-IDF comparison model"],
              ["src/translate.py", "Hindi pehchan aur translation"],
              ["src/credibility.py", "Source bharose ka hint"],
              ["src/report.py", "PDF report banana"],
              ["train.py", "Apna BERT model train karna"],
              ["data/sample_data.csv", "Sample data"],
              ["tests/", "Automated tests"],
              ["docs/", "Ye explanation PDF"],
              ["web/", "Vercel ke liye Next.js version (optional)"],
          ], [55 * mm, 115 * mm])]

# Limitations
story += [p("13. Limitations - sach-sach", h1)]
story += bullets([
    "BERT likhne ka pattern dekhta hai, tathya nahi. Ek line ki raay (opinion) par result ka matlab nahi banta - poori news par sabse sahi kaam karta hai.",
    "Model kabhi-kabhi hadd se zyada confidence dikhata hai, 100% tak. Asal zindagi me itna pakka kuch nahi hota.",
    "Photo dhundli ho to OCR galat text nikal sakta hai, phir result bhi galat ho sakta hai.",
    "Hindi support translation par nirbhar hai - translation galat to result bhi bigad sakta hai.",
    "Source verification ek hint hai, saboot nahi. Search kabhi-kabhi block bhi ho sakti hai, tab app saaf bata deti hai.",
    "Pehli baar model download hone me time lagta hai (BERT lagbhag 440 MB).",
    "TF-IDF model chhote sample data par trained hai, isliye use sirf comparison ke liye rakha hai.",
])

# Q&A
qa = [
    ("Sawaal: BERT kya hai aur tumne yahi kyun chuna?",
     "Jawab: BERT Google ka language model hai jo vaakya ka matlab samajhta hai, sirf shabd nahi ginata. "
     "Fake news pakadne me matlab samajhna zaroori hai, isliye purane TF-IDF jaise tareekon se BERT better hai."),
    ("Sawaal: Model tumne khud train kiya hai?",
     "Jawab: Nahi, sach ye hai ki maine Hugging Face ka ek fine-tuned BERT model use kiya hai aur author ko credit diya hai. "
     "Lekin project me train.py hai jisse main apne data par khud model fine-tune kar sakta hoon."),
    ("Sawaal: Label mapping kya hai aur ye kyun important hai?",
     "Jawab: 0 matlab FAKE, 1 matlab REAL. Ye ulta ho jaye to har result ulta ho jayega. Maine ise model card se lekar "
     "asal examples par test karke confirm kiya hai."),
    ("Sawaal: Photo/video/awaaz se news kaise check hoti hai?",
     "Jawab: Har input ko pehle text me badla jata hai - photo se OCR, awaaz se whisper transcription, "
     "video se dono. Phir text BERT ke paas jata hai. Matlab ek hi dimaag, kai kaan-aankhein."),
    ("Sawaal: Source verification kaise kaam karta hai?",
     "Jawab: News ke main shabdon se Google News aur Bing News par search hoti hai. Bharosemand sources par "
     "matching coverage mili to link dikhte hain, nahi mili to chetaavni. Ye cross-check hai, saboot nahi."),
    ("Sawaal: Hindi news kaise chalti hai jab model English ka hai?",
     "Jawab: System Hindi pehchan kar pehle English me translate karta hai, phir BERT ko deta hai."),
    ("Sawaal: Accuracy kitni hai?",
     "Jawab: Maine 5 real aur 5 fake examples par test kiya, 10/10 sahi nikle. Lekin ye chhota test hai, "
     "isliye main bade accuracy ke daave nahi karta. Model card par uske apne number diye hain."),
    ("Sawaal: Is project ki sabse badi kamzori kya hai?",
     "Jawab: Model pattern dekhta hai, tathya nahi. Isliye source verification joda hai taaki dono mila kar "
     "behtar faisla ho."),
    ("Sawaal: Aage isme kya sudhaar karoge?",
     "Jawab: Apne data par model fine-tune karna, Hindi ke liye multilingual BERT, aur WhatsApp bot banana "
     "taaki log forward check kar saken."),
    ("Sawaal: Deployment kaise kiya?",
     "Jawab: Streamlit Cloud par free deploy hai, GitHub repo se juda hai - code push karo, site apne aap update."),
]
story += [p("14. Interview ke sawaal-jawab (Hinglish me)", h1)]
for q, a in qa:
    story += [p(f"<b>{q}</b>", body), p(a, body)]

# Scripts
story += [p("15. Ek minute me project explain karo (bolne ki script)", h1),
          p("\"Mera project hai Fake News Detection with BERT. Isme user news ko text, photo, video, awaaz ya link - "
            "kisi bhi roop me de sakta hai. System har input ko pehle text me badalta hai - photo se OCR, awaaz se "
            "transcription - phir BERT model batata hai ki news real hai ya fake, confidence ke saath. Saath me source "
            "verification bhi hai jo web par search karke batata hai ki ye khabar bharosemand sources par mili ya nahi. "
            "Hindi news bhi chalti hai. App Streamlit par live hai aur koi bhi use kar sakta hai.\""),
          p("16. Teen minute me project explain karo (bolne ki script)", h1),
          p("\"Problem ye hai ki WhatsApp aur social media par fake news bohot tez failti hai aur aam aadmi ko pata nahi "
            "chalta ki kya sach hai. Mera project isi ka hal hai. Isme paanch input hain - text, news URL, image, video "
            "aur voice. Har input ko pehle text me badla jata hai: image se Tesseract OCR, voice se faster-whisper "
            "transcription, video se ffmpeg aur OpenCV ki madad se awaaz aur frames dono, aur URL se article ka text. "
            "Agar news Hindi me hai to pehle English me translate hoti hai. Phir text BERT model ke paas jata hai - "
            "ye ek fine-tuned bert-base-uncased model hai jo real aur fake news ke pattern seekha hua hai. Model REAL "
            "aur FAKE dono ki probability deta hai, aur hum confidence ke saath result dikhate hain. Sirf model par "
            "bharosa na ho, isliye source verification bhi hai - Google News aur Bing par search karke batata hai ki "
            "khabar bharosemand sources par hai ya nahi. Ek TF-IDF baseline model se comparison bhi dikhta hai taaki "
            "pata chale BERT kyun better hai. Report download, history aur sample news bhi hain. App Streamlit Cloud "
            "par live hai. Ek sach baat - model pattern dekhta hai, tathya nahi, isliye hum ise prediction kehte hain, "
            "pakki fact-check nahi. Aage main apne data par model fine-tune karke Hindi ke liye multilingual version "
            "banana chahta hoon.\""),
          Spacer(1, 6 * mm),
          p("<b>Yaad rakhne wali baatein:</b> model ka naam aur label mapping, har input text me kaise badalta hai, "
            "source verification hint hai saboot nahi, aur accuracy ke jhoothe daave kabhi mat karna. "
            "Itna saaf bol diya to interviewer khush ho jayega. All the best, bro!", body)]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                        topMargin=18 * mm, bottomMargin=18 * mm,
                        title="Fake News Detection - Hinglish Explanation",
                        author="Pururaj Chauhan")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", OUT)
