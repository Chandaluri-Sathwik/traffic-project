import smtplib
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

def send_shaastra_email(receiver_email):
    sender_email = os.environ.get("SMTP_SENDER_EMAIL")
    app_password = os.environ.get("SMTP_APP_PASSWORD")
    if not sender_email or not app_password:
        raise RuntimeError("SMTP_SENDER_EMAIL and SMTP_APP_PASSWORD must be set before sending email.")
    
    smtp_server = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))

    msg = MIMEMultipart('alternative')
    msg['Subject'] = "Invitation to Exhibit at Shaastra Expo 2026"
    msg['From'] = sender_email
    msg['To'] = receiver_email

    try:
        with open("email_template.html", "r", encoding="utf-8") as f:
            html_content = f.read()
    except FileNotFoundError:
        print("Error: email_template.html not found.")
        return

    text_part = MIMEText("You are invited to Shaastra Expo 2026. Please enable HTML to view this email.", 'plain')
    html_part = MIMEText(html_content, 'html')

    msg.attach(text_part)
    msg.attach(html_part)

    try:
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, app_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        print(f"Email sent successfully to {receiver_email}")
    except Exception as e:
        print(f"Failed to send to {receiver_email}. Error: {e}")

if __name__ == "__main__":
    send_shaastra_email("aishwarrya@respark.iitm.ac.in")
