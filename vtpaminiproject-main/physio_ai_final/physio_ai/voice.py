from gtts import gTTS

def speak(text, lang='en'):
    tts = gTTS(text=text, lang=lang)
    tts.save("static/audio/voice.mp3")