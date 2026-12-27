
from embeddings import encoder_passages, encoder_question

textes = [
    "Pour économiser l'énergie, utiliser des appareils efficaces.",
    "Le chauffage et la climatisation influencent la consommation."
]

vecteurs = encoder_passages(textes)
question = encoder_question("Comment réduire ma consommation électrique ?")

print("Dimensions des passages :", vecteurs.shape)
print("Dimensions de la question :", question.shape)
print("Norme du vecteur :", round(float((question ** 2).sum() ** 0.5), 4))
