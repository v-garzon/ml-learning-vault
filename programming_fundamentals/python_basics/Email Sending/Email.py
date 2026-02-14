from email.message import EmailMessage
# from secrets import EPASSWORD as password
import ssl
import smtplib

email_sender = 'xxx@gmail.com'
email_password = 'xxx'

email_receiver = 'xxx@gmail.com'

subject = "Hello World!"
body = """
This email was send from a python code.
"""

em = EmailMessage()
em['From'] = email_sender
em['To'] = email_receiver
em['Subject'] = subject
em.set_content(body)

context = ssl.create_default_context()

with smtplib.SMTP_SSL('smtp.gmail.com', 465, context=context) as smtp:
    smtp.login(email_sender, email_password)
    smtp.sendmail(email_sender, email_receiver, em.as_string())