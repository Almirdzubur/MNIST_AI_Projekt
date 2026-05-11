# Importerar biblioteken som behövs för gränssnitt, modell-inläsning och bildbehandling.
import streamlit as st
import joblib
import numpy as np
from PIL import Image, ImageOps, ImageFilter

# Läser in den färdigtränade modellen från fil.
# Den här modellen skapades i train_model.py och används här bara för prediktion.
model = joblib.load("best_mnist_model.pkl")

# Visar rubriken överst i Streamlit-appen.
st.title("MNIST Sifferigenkänning")

# Kort instruktion som berättar vad användaren ska göra.
st.write("Ladda upp en bild på en handskriven siffra mellan 0 och 9.")

# Skapar ett uppladdningsfält som bara accepterar vanliga bildformat.
uploaded_file = st.file_uploader(
    "Välj en bild",
    type=["png", "jpg", "jpeg"]
)
# All kod nedan körs först när användaren faktiskt har valt en bild.
if uploaded_file is not None:

    # Öppnar den uppladdade filen som en PIL-bild så att vi kan bearbeta den.
    image = Image.open(uploaded_file)

    # Visar originalbilden i appen så användaren ser vad som laddades upp.
    st.image(image, caption="Uppladdad bild", width=200)

    # Gör om bilden till gråskala.
    # Efter detta har varje pixel bara ett ljushetsvärde i stället för RGB-kanaler.
    image = image.convert("L")

    # Gör om bilden till en numpy-array så att pixlarna lätt kan bearbetas matematiskt.
    image_array = np.array(image)

    # Inverterar färgerna så att siffran blir ljus och bakgrunden mörk.
    # Det matchar MNIST bättre, där siffrorna vanligtvis är ljusa mot mörk bakgrund.
    image_array = 255 - image_array

    # Trösklar bilden: svaga grå toner tas bort och kvarvarande pixlar blir helt vita.
    # Det minskar brus och gör siffrans form tydligare för modellen.
    image_array = (image_array > 50).astype(np.uint8) * 255

    # Kontrollerar vilka rader och kolumner som innehåller någon del av siffran.
    # På så sätt kan vi hitta området där själva tecknet finns.
    rows = np.any(image_array > 0, axis=1)
    cols = np.any(image_array > 0, axis=0)

    # Om vi hittar vita pixlar beskär vi bort tomma marginaler runt siffran.
    if rows.any() and cols.any():
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        image_array = image_array[y_min:y_max + 1, x_min:x_max + 1]

    # Läser ut höjd och bredd efter beskärning.
    h, w = image_array.shape

    # Gör arbetsytan kvadratisk med samma längd på båda sidor.
    # Det gör att bilden kan skalas om till 28x28 utan att siffran sträcks snett.
    size = max(h, w)

    # Skapar en svart kvadratisk bakgrund där siffran ska placeras i mitten.
    square = np.zeros((size, size), dtype=np.uint8)

    # Räknar ut hur mycket siffran ska flyttas för att centreras.
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    # Klistrar in den beskurna siffran mitt i den kvadratiska bilden.
    square[y_offset:y_offset + h, x_offset:x_offset + w] = image_array

    # Gör tillbaka arrayen till en PIL-bild för fortsatt bildbehandling.
    processed_image = Image.fromarray(square)

    # Lägger till en svart kant runt siffran så att den får lite luft.
    # Det liknar hur siffrorna ofta är placerade i MNIST-datasetet.
    processed_image = ImageOps.expand(processed_image, border=10, fill=0)

    # Gör strecken lite tjockare så att tunna handritade linjer blir lättare att känna igen.
    processed_image = processed_image.filter(ImageFilter.MaxFilter(3))

    # Skalar bilden till exakt 28x28 pixlar eftersom modellen tränades på det formatet.
    processed_image = processed_image.resize((28, 28))

    # Visar den färdigbearbetade bilden så användaren kan jämföra med originalet.
    st.image(processed_image, caption="Bild efter bearbetning", width=150)

    # Gör om den bearbetade bilden till array igen för att kunna skicka in den till modellen.
    final_array = np.array(processed_image)

    # Normaliserar pixelvärden från intervallet 0-255 till 0-1.
    # Det måste göras eftersom modellen tränades på normaliserad data.
    final_array = final_array / 255.0

    # Plattar ut bilden från 28x28 till en rad med 784 värden.
    # Modellen förväntar sig en tvådimensionell matris: antal bilder x antal features.
    final_array = final_array.reshape(1, 784)

    # Modellen gissar vilken siffra bilden föreställer.
    prediction = model.predict(final_array)

    # Skriver ut modellens svar i gränssnittet.
    st.write(f"Modellen tror att siffran är: {prediction[0]}")