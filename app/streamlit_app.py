import streamlit as st 
from PIL import Image
from io import BytesIO
import os ,sys
sys.path.append(os.path.dirname(os.path.dirname(__file__))) 
#now import polished modules
from src import chatbot_respone
from src import text_generator
from src import image_genrator


#Streamlit UI setup 
st.set_page_config(page_title="Multimodal Chatbot(Hybrid Bot)", layout="wide")
st.title("Multimodel Chatbot (Gemini + FAISS Hybrid)")


#chat history container 
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
    
#Sidebar Input 

st.sidebar.header("User Input")
user_text = st.sidebar.text_input("Enter your message:")
user_image = st.sidebar.file_uploader("Upload an image(optinal):",type=["png", "jpg", "jpeg"])

#submint button 
if st.sidebar.button("go"):
    
    #Add user input to chat history
    if user_text:
        st.session_state.chat_history.append(("you", user_text))
    
    #Handle image upload 
    if user_image:
        img = Image.open(user_image)
        img_path = os.path.join("data", "temp_uploaded.png")
        img.save(img_path)
        st.session_state.chat_history.append(("you(image)", f"Uploaded{user_image.name}"))
        
        # Generate description using gemini 
        img_desc = text_generator.image_chat(user_image.name)
        st.session_state.chat_history.append(("Bot", img_desc))
        
        # Generate hybird response (text + Faiss + classifier)
        
        if user_text:
            bot_reply = chatbot_respone.get_response(user_text)
            st.session_state.chat_history.append(("Bot", bot_reply))

#Display chat history 

for sender, maessage in st.session_state.chat_history: 
    if sender.startswith("you"):
        st.markdown(f"**{sender}:**{maessage}")
    else:
        st.markdown(f"**{sender}:** {maessage}")


st.sidebar.header("Text to Image Generator")
image_prompt = st.sidebar.text_input("Enter prompt for image generation:")
if st.sidebar.button("Generate Image"):
    if image_prompt:
        generated_files = image_genrator.generate_image(image_prompt)
        for file_path in generated_files:
            img = Image.open(file_path)
            st.image(img, caption=os.path.basename(file_path), use_column_width=True)
            
         