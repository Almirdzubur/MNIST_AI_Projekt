# Startade genom att importerar bibliotek som behövs till projektet

import numpy as np
import joblib

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Hämtar MNIST-datasetet från OpenML.
# Datasetet innehåller 70 000 bilder av handskrivna siffror, där varje bild är 28x28 pixlar.
print("Laddar ner MNIST-data...")

mnist = fetch_openml("mnist_784", version=1, cache=True, as_frame=False)


# X innehåller bilddatan.
# Varje rad motsvarar en bild och varje bild består av 784 pixelvärden.
X = mnist["data"]

# y innehåller facit för varje bild, alltså vilken siffra bilden föreställer.
# OpenML levererar target som text, därför konverteras den till heltal.
y = mnist["target"].astype(np.uint8)


print("Data är laddad!")
print("Antal bilder:", X.shape[0])
print("Antal features per bild:", X.shape[1])


# Normaliserar pixelvärdena så att de ligger mellan 0 och 1 i stället för 0 och 255.
# Det ger oftast stabilare träning och gör datan mer konsekvent mellan träning och prediktion.
X = X / 255.0


# Delar upp datan i träningsdel och testdel.
# Träningsdatan används när modellerna lär sig mönster.
# Testdatan hålls undan och används först efter träningen för att mäta hur bra modellen generaliserar.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,       # 20% av datan används som testdata
    random_state=42,     # gör att uppdelningen blir samma varje gång
    stratify=y           # ser till att alla siffror fördelas jämnt
)

# För att hålla körtiden rimlig använder skriptet bara en del av träningsdatan.
# Det gör jämförelsen mellan modeller snabbare, även om maximal noggrannhet kan bli något lägre.
X_train_small = X_train[:20000]
y_train_small = y_train[:20000]


# Skapar tre olika klassificeringsmodeller som ska jämföras på samma testdata.
models = {
    # Logistic Regression lär sig vikter för varje pixel och fungerar ofta bra som baslinje.
    "Logistic Regression": LogisticRegression(max_iter=1000),

    # Random Forest bygger många beslutsträd och låter dem rösta fram slutresultatet.
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),

    # KNN tittar på de närmaste exemplen i träningsdatan och väljer vanligaste klassen bland dem.
    "KNN": KNeighborsClassifier(n_neighbors=3)
}


# Variabler som håller reda på bästa modellen under jämförelsen.
best_model = None
best_model_name = ""
best_accuracy = 0


# Går igenom modellerna en i taget och utvärderar dem på exakt samma testmängd.
for name, model in models.items():

    print("\n==============================")
    print("Tränar modell:", name)

    # Anpassar modellen till träningsdatan.
    # Här lär sig modellen kopplingen mellan pixelmönster och rätt siffra.
    model.fit(X_train_small, y_train_small)

    # Låter modellen förutsäga siffrorna i testdatan som den inte tränats på.
    y_pred = model.predict(X_test)

    # Räknar ut accuracy, alltså andelen rätt klassificerade bilder.
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(accuracy, 4))

    # Confusion Matrix visar för varje riktig siffra vilka siffror modellen svarade.
    # Där syns det tydligt vilka siffror modellen ofta blandar ihop.
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Classification Report visar precision, recall och F1-score per klass.
    # Det ger en mer detaljerad bild än accuracy ensam.
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Om den här modellen är bättre än tidigare kandidater sparas den som ny bästa modell.
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


print("\n==============================")

# Skriver ut vilken modell som vann jämförelsen.
print("Bästa modell:", best_model_name)
print("Bästa accuracy:", round(best_accuracy, 4))


# Sparar den bästa modellen till disk så att den kan laddas i appen utan att tränas om.
joblib.dump(best_model, "best_mnist_model.pkl")

print("Modellen sparades som best_mnist_model.pkl")