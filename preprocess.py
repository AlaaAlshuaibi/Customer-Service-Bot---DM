# preprocessing nlp 
import nltk
from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer
import re

# nltk downloads
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# preprocess class
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
def preprocess(text):
  #for removing symbols
  text = re.sub('[^A-Za-z]+', ' ', text)
  text = re.sub(r'[?|!|\'|"|#|,+]', r'', text) 

  #for removing numbers
  text  = ''.join((x for x in text if not x.isdigit())) 

  #Tokenization:
  token=word_tokenize(text.lower())

  #stop word removal:
  clean_text = [word for word in token if word not in stopwords.words("english")]
  
  #Stemming
  clean_text = [stemmer.stem(word) for word in clean_text]

  #Lemmetize
  clean_text = [lemmatizer.lemmatize(word) for word in clean_text]

  #Joining tokens into text
  clean_text = ' '.join(clean_text)

  return clean_text
