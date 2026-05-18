# ---------------- Libraries ----------------
import csv                                                                                  # Library to read CSV files 
import math                                                                                 # Library to access math functions
import numpy as np                                                                          # Library to access numerical operations and data structures
import matplotlib.pyplot as plt                                                             # Library to create visualizations
from collections import Counter, defaultdict                                                # Libraries to access data structures for counting and storing data


# ---------------- Provided Code ----------------
class MultiNomialNaiveBayes:
  def __init__(self):
    self.vocab = set()                                                                      # Number of unique words in the training data
    self.class_priors = {}                                                                  # Prior probabilities for each class
    self.word_likelihoods = defaultdict(dict)                                               # Likelihood of each word given a class
    self.class_word_counts = defaultdict(Counter)                                           # Number of words in each class
    self.class_totals = defaultdict(int)                                                    # Total number of words per class


  def tokenize(self, text):                                                                 # Word tokenization, converts to lowercase and splits words by whitespace
    return text.lower().split()


  def fit(self, documents, labels):                                                         # Training the model by calculating prior probabilities and likelihoods
    total_docs = len(documents)
    class_counts = Counter(labels)

    for label in class_counts:                                                              # Calculate the prior probabilities for each class
      self.class_priors[label] = class_counts[label] /total_docs

    for doc, label in zip(documents, labels):                                               # Calculate the likelihood of each word given a class using Laplace smoothing
      words = self.tokenize(doc)
      self.vocab.update(words)
      self.class_word_counts[label].update(words)
      self.class_totals[label] += len(words)

    V = len(self.vocab)                                                                     # Number of unique words in the training data

    for label in class_counts:                                                              # Calculate the likelihood of each word given a class using Laplace smoothing
      for word in self.vocab:
          count = self.class_word_counts[label][word]
          self.word_likelihoods[label][word] = (count+1)/(self.class_totals[label]+V)


  def predict(self, document):                                                              # Predict the class label for a new document
    words = self.tokenize(document)
    scores= {}


    for label in self.class_priors:                                                         # Calculate the log-probability score for each class using the prior probabilities and likelihoods
      score = math.log(self.class_priors[label])

      for word in words:
        if word in self.vocab:                                                              # Only consider words that are in the vocabulary
          score += math.log(self.word_likelihoods[label][word])

      scores[label] = score

    return max(scores, key = scores.get)
  

# ---------------- Part 1 ----------------
'''
Function to read reviews and labels from the provided CSV file
'''
def reviews(filePath):
  documents = []
  labels = []

  with open(filePath, 'r') as file:                                                        # Read the reviews and labels from the CSV file
    csvFile = csv.reader(file)
    for line in csvFile:
      review = line[0].strip()
      label = line[1].strip()

      documents.append(review)
      labels.append(label)

  return documents, labels


'''
Function to split the reviews and labels into training and testing 
sets using a 70-30 split
'''
def splitQ1(documents, labels):
  trainDocs = []
  trainLabels = []
  testDocs = []
  testLabels = []
  
  docXLabel = list(zip(documents, labels))                                                 # Combine documents and labels
  split = 0.7 * len(docXLabel)                                                             # Index for splitting the data into training and testing sets
  trainSet = docXLabel[:int(split)]                                                        # Training set
  testSet = docXLabel[int(split):]                                                         # Testing set
  trDocs, trLabels = zip(*trainSet)                                                        # Unzip the training set into documents and labels
  teDocs, teLabels = zip(*testSet)                                                         # Unzip the testing set into documents and labels

  for doc in trDocs:                                                                       # Store the training document
    trainDocs.append(doc)

  for label in trLabels:                                                                   # Store the training labels
    trainLabels.append(label)

  for doc in teDocs:                                                                       # Store the testing documents
    testDocs.append(doc)

  for label in teLabels:                                                                   # Store the testing labels
    testLabels.append(label)

  return  trainDocs, trainLabels, testDocs, testLabels


'''
Function to print output of the Multinomial Naive Bayes model 
on the test set and some sample reviews
'''
def question1():
  print("# ---------------- Question 1 ----------------")
  documents, labels = reviews("reviews.csv")                                               # Load the reviews and labels from the CSV file
  trainDocs, trainLabels, testDocs, testLabels = splitQ1(documents, labels)                  # Split the data into training and testing sets

  model = MultiNomialNaiveBayes()                                                          # Create an instance of the Multinomial Naive Bayes model
  model.fit(trainDocs, trainLabels)                                                        # Train the model on the training data

  correctPred = 0
  for doc, labelt in zip(testDocs, testLabels):                                            # Predict the class labels for the test documents and compare with the true labels
    predictions = model.predict(doc)
    if predictions == labelt:
      correctPred += 1
    
  accuracy = correctPred / len(testDocs)                                                   # Calculate the accuracy of the model
  print(f"Accuracy: {accuracy:.2f}")                                                       # Print the accuracy of the model

  sample_reviews = ["I had a terrible experience with this company", 
                    "This is a great company with excellent customer service",
                    "I was really disappointed with this product",
                    "The service is too expensive for what it offers"]                    # Reviews to predict the output of
    
  for review in sample_reviews:                                                           # Print the review and the predicted class labels
    print(f"Review: {review}")
    print(f"Prediction: {model.predict(review)}\n")


# ---------------- Part 2 ----------------
'''
Function to read the heart disease dataset from the provided CSV file and 
store the features and target variable in separate lists
'''
def heart(filePath):
  with open(filePath, 'r') as file:                                                        # Read the CSV file contents for the heart disease dataset
    csvFile = csv.reader(file)
    rows = list(csvFile)

  age =[]
  cp =[]
  thalach = []
  target = []
  rows = rows[1:]                                                                          # Skip the header row of the CSV file

  for row in rows:                                                                         # Store the features and target variable in separate lists
    ageHeart = row[0].strip()
    cpHeart = row[1].strip()
    thalachHeart = row[2].strip()
    targetHeart = row[3].strip()

    age.append(ageHeart)
    cp.append(cpHeart)
    thalach.append(thalachHeart)
    target.append(targetHeart)

  cpOneHot = []                                                                             # One-hot encode the 'cp' feature, which has 4 categories (1, 2, 3, 4)
  for cpValue in cp:
    row = [0, 0, 0, 0]
    row[cpValue-1] = 1
    cpOneHot.append(row)
  
  cpOneHot = np.array(cpOneHot)
  xHeart = np.column_stack((age, cpOneHot, thalach))                                         # Combine the features into a single array
  yHeart = np.array(target)                                                                  # Convert the target variable to a numpy array
  featureHeart = ["age","thalach", "cp1", "cp2", "cp3", "cp4"]                               # List of feature names

  return xHeart, yHeart, featureHeart


'''
Function to split the heart disease dataset into training and testing sets 
using a 70-30 split
'''
def splitQ2(xHeart, yHeart):
  trainX = []
  trainY = []
  testX = []
  testY = []
  
  xXY = list(zip(xHeart, yHeart))                                                          # Combine x and y vectors
  split = 0.7 * len(xXY)                                                                   # Index for splitting the data into training and testing sets
  trainSet = xXY[:int(split)]                                                              # Training set
  testSet = xXY[int(split):]                                                               # Testing set
  trX, trY = zip(*trainSet)                                                                # Unzip the training set into x and y
  teX, teY = zip(*testSet)                                                                 # Unzip the testing set into x and y

  for row in trX:                                                                          # Store the training x
    trainX.append(row)

  for value in trY:                                                                        # Store the training y
    trainY.append(value)

  for row in teX:                                                                          # Store the testing x
    testX.append(row)

  for value in teY:                                                                        # Store the testing y
    testY.append(value)

  return  np.array(trainX), np.array(trainY), np.array(testX), np.array(testY)


'''
Function to scale the features of the heart disease dataset using min-max normalization
'''
def scaling(xTrain, xTest):
  mu = xTrain.mean(axis=0)                                                                      # Calculate the mean of the training data for each feature
  sigma = xTrain.std(axis=0)                                                                    # Calculate the standard deviation of the training data for each feature
  sigma[sigma == 0] = 1                                                                         # Avoid division by zero by setting standard deviation to 1
  xTrainScaled = (xTrain - mu) / sigma                                                          # Scale the training data using min-max normalization
  xTestScaled = (xTest - mu) / sigma                                                            # Scale the testing data using the same mean and standard deviation as the training data

  return xTrainScaled, xTestScaled


'''
Function to convert linear output to a probability between 0-1 using the sigmoid function
'''
def sigmoid(z): 
  return 1 / (1 + np.exp(-z))


'''
Function to train a logistic regression model using gradient descent and 
return the weights, bias, and costs
'''
def training(xTrain, yTrain):
  rows, columns = xTrain.shape
  weight = np.zeros(columns, dtype=float)
  bias = 0.0
  costs = []

  for variable in range(iters):                                                                 # Train the logistic regression model using gradient descent
    z = xTrain @ weight + bias
    p = sigmoid(z)

    cost = -np.mean(yTrain * np.log(p + 1e-9) + (1 - yTrain) * np.log(1 - p + 1e-9))
    costs.append(cost)

    dw = (1 / rows) * (xTrain.T @ (p - yTrain))
    db = (1 / rows) * np.sum(p - yTrain)

    weight -= lr * dw
    bias -= lr * db

  return weight, bias, costs


'''
Function to predict the class labels for the heart disease dataset using the logistic regression model
'''
def logistics(xHeart, yHeart, bias):
  probability = sigmoid(xHeart @ weight + bias)                                                  # Calculate the predicted probabilities using the logistic regression model
  return(probability >= 0.5)


'''
Function to calculate the evaluation metrics (accuracy, precision, recall, Score) 
for the logistic regression model
'''
def metrics(yTrue, yPredicted):
  tp = np.sum((yTrue == 1) & (yPredicted == 1))                                                  # Calculate true positives
  tn = np.sum((yTrue == 0) & (yPredicted == 0))                                                  # Calculate true negatives
  fp = np.sum((yTrue == 0) & (yPredicted == 1))                                                  # Calculate false positives
  fn = np.sum((yTrue == 1) & (yPredicted == 0))                                                  # Calculate false negatives

  accuracy = ((tp + tn) / len(yTrue))                                                            # Calculate accuracy
  precision = (tp / (tp + fp + 1e-9))                                                            # Calculate precision
  recall = (tp / (tp + fn + 1e-9))                                                               # Calculate recall
  Score = (2 * (precision * recall) / (precision + recall + 1e-9))                               # Calculate score

  return accuracy, precision, recall, Score


'''
Function to train the logistic regression model on the heart disease dataset, 
predict the class labels for the test set, and print the evaluation metrics and cost information
'''
def modelHeart(xTrain, yTrain, xTest, yTest, featureHeart):
  weight, bias, costs = logistics(xTrain, yTrain)                                                # Train the logistic regression model and get the weights, bias, and costs

  yPrediction = logistics(xTest, yTest, bias)                                                    # Predict the class labels for the test set using the logistic regression model
  accuracy, precision, recall, Score = metrics(yTest, yPrediction)                               # Calculate the evaluation metrics for the logistic regression model

  print("\nEstimated Parameters:")
  print(f"Intercept: {bias:.6f}")
  print("Coefficients:")
  for name, coef in zip(featureHeart, weight):
    print(f"  {name}: {coef:.6f}")

  print("\nEvaluation Metrics:")
  print(f"Accuracy:  {accuracy:.3f}")
  print(f"Precision: {precision:.3f}")
  print(f"Recall:    {recall:.3f}")
  print(f"F1-score:  {Score:.3f}")

  print("\nTraining / Cost Info:")
  print(f"Initial cost: {costs[0]:.6f}")
  print(f"Final cost:   {costs[-1]:.6f}")
  print("Cost behavior: cost should generally decrease and then plateau as gradient descent converges.")

  print("\nSample Cost Points (iteration, cost):")
  k = min(10, len(costs))
  for i in range(k):
    print(f"({i}, {costs[i]:.6f})")
  if len(costs) > k:
    print("...")

  # Cost function graph
  plt.plot(costs)
  plt.xlabel("Iteration")
  plt.ylabel("Cost (Cross-Entropy)")
  plt.title("Logistic Regression Cost over Iterations (Heart Dataset)")
  plt.show()

  return

'''
Fu
'''
def question2():
  print("---------------- Question 2 ----------------")
  xHeart, yHeart, featureHeart = heart("ModifiedHeartDisease.csv")                                # Load the heart disease dataset and get the features, target variable, and feature names

  xTrain, xTest, yTrain, yTest = splitQ2(xHeart, yHeart)                                          # Split the heart disease dataset into training and testing sets
  xTrain, xTest = scaling(xTrain, xTest)                                                          # Scale the features of the training and testing sets 

  modelHeart(xTrain, yTrain, xTest, yTest, featureHeart)                                          # Train the logistic regression model, predict class labels, and print results


# ---------------- Main ----------------
if __name__ == "__main__":
  question1()
  question2()