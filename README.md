
# this project is a comparison between models to monitor their capabilities ,pros and cons in binary-classification(creditcard fraud detection)

### 1. Problem Description



* Business scenario : 
        -- detecting fraudulent transactions hold high importance due to lost money from faculties and customers.
        -- in this scenario finding patterns to automaticly detect frauds can be helpfull not only for inter mediaries(banks) but
        --   also for customers using their services. and miss labeling frauds can have massive effect on business.

* Objective : predicting fraudulent transactions
* Dataset : kaggle fraud detection dataset

### 2. Data Analysis



v1-v28 features were mean-centered and most likely standardized before-hand. 
most transactions were less than 5.6$ .




Number of Features:
    dataset originally had 30 features.
# step1 : after analysing the data with using "mutual_info_classif" , it turned out most features dont have linear realtion with their labels
# step2 : training 2 deep "Random forest Classifier" and "Decision Tree Classifier" models in order too extract most effective features.
# step3 : comparing results from two models and "mutual info" to identify top features.
# step4 : 12 features were selected , but all models from this project have been trained on both full-featured data and selected features both.

corr top features    :          [V17,V14,V12,V10,V16,V3,V7,V18,V1,V9,V5,V6]   top 12                   
mutual info features :          [V17,V14,V12,V10,V11,V16,V4,V3,V18,V9,V7]     top 11
dec-tree top features:          [V17,V14,V10,V26,V21,V6,V4,V7,V16,V1,Time,V3] top 12
random-forest top features:     [V17,V12,V14,V16,V11,V10,V9,V7,V4,V18,V26,V3] top 12

# top features are mainly results of random-forest and mutual_inf due to their similarity.

selected features : 12 
  [V17,V12,V14,V16,V11,V10,V9,V7,V4,V18,V26,V3]

# its needed to say that 4 columns were added to the dataset after realizing some transactions had amount of 0.0.
added columns have the encoded info from amount column turned into 4 bins:
     'Zero_transactions' : 0.0 $
    'Micro-transactions' : 0-1 $
    'Small-transactions' : 1-50 $
    'Large-transactions' : above 50 $

# the added columns were compared with descrete masking to other features and due to low correlation were droped before train/test split.



Class Distribution and Number of Samples:

    -- after removing 1081 duplicates from 284807 transactions, 283726 remained.
        legit(0)    283253
        fraud(1)       473

Missing Values: No missing values 

### 3. Initial Hypothesis

1. Which model do you expect to perform best for fraud detection? Why?
    -- KNN is expected to perform better due to non-linear relation between features are more likely.

2. Which metric is more important for this problem: Precision, Recall, or F1-score? Why?

    -- because miss-classification has more cost when facing class-imbalanced data metric like accuracy will be misleading if
        we label all transactions legit,we have almost 99 percent accuracy. 

    -- we expect "Recall" to hold more importance due to cost of FN(false-negative),witch represents legitimized fradulent transaction.
        the cost of latter is bank and user both lose their money while labeling FP(false positive) can be fixed with less cost.

    -- precision can hold importance but in this case we are not prioritizing "user-experience" so although its an miportant metric we 
        expect Recall to hold more value/cost.

    -- like precision it holds importance to find a balanced approach,meaning a model that is sensitive to fraud but wont ruin customers
        experience so much that they decide other competetors worth trying.still losing money has more effect on customers and bank so 
        comparing "Recall" scores will be the primary focus of this project.


3. What do you expect to happen if the model predicts all transactions as legitimate?

    -- as it was mentioned we get extremely high accuracy while dealing with a highly problematic and costly false negatives.

4. Do you expect feature scaling to significantly affect KNN performance?

    -- because KNN is a distance based model if we dont scale some features may misslead model to give it more value than its real effect 
        on labeling. e.g: amount of transactions usually have higher magnitude than some other features.so it will have more effect on calculated
        distance while an encoded feature representing the region of transaction hold same or more value on detecting fraud while it is ignored by
        model due its low effect on calculated distance.

5. Do you expect the Decision Tree to overfit? Why?
    
    -- yes,because the data is class-imblaanced in order to find a pure branch of fraudulent transaction,model needs to go very deep while creating strict rules witch may be true in training dataset while in real-time data it is just a coincidence(example : all transactions from this location are fradulent) for classification witch may fail if the feature in a test set hold mildly different value,it will end up memorizing specific data (even if it is a noise) while failing to understand the concept of fraud.

    -- summary :strict,greedy and complex nature of decision trees are indicators of not-ideal model for class-imbalanced data.

### to be explained:

    - Was your initial hypothesis correct?
        -- yes!
    - Which model performed best? 
        -- In all 3 precision,recall and f1 score metrics "KNN" performed best.
 # Logestic regression report
  ## cross-val report :
                        full-data   12-features
    Reliable precision:     0.87       0.87 
    Reliable recall:        0.59       0.59
    Reliable F1-score:      0.68       0.68

  ## confusion matrix : 
  
legit   56642 (TP)   9  (FP)
fraud    40   (FN)   55 (TN)
        legit       fraud

            full_data	12_feat
accuracy	0.999119	0.999137
precision	0.578947	0.578947
recall	    0.846154	0.859375
f1	        0.687500	0.691824

 # KNN report 

  ## cross-val report :
                        full-data  12-features
    Reliable precision:     0.85       0.84
    Reliable recall:        0.73       0.74
    Reliable F1-score:      0.78       0.78
  ## confusion matrix :
  K-Nearest Neighbors: n_neighbors = 5

legit   56650 (TP)   1  (FP)
fraud    24   (FN)   71 (TN)
        legit       fraud

  ## scaled vs not-scaled
 	    full_data_NS	  full_data_scaled	 12_feat_NS	 12_feat_scaled
accuracy	0.998361	   0.999418	         0.999559	   0.999559
precision	0.021053	   0.684211	         0.747368	   0.747368
recall	    1.000000	   0.955882	         0.986111	   0.986111 
f1	        0.041237	   0.797546	         0.850299	   0.850299

-- full_data_NS -> 
 # decision-tree report 
  ## cross-val report : max_depth = 5

                        full-data  12-features
    Reliable precision:     0.73      0.85
    Reliable recall:        0.78      0.75
    Reliable F1-score:      0.64      0.79

  ## confusion matrix : depth = 5
    legit   56645 (TP)   6  (FP)
    fraud    35   (FN)   60 (TN)
            legit       fraud

	           dt_full	 dt_12
accuracy	  0.998996	 0.999172
precision	  0.694737	 0.694737
recall	      0.702128	 0.785714
f1	          0.698413	 0.737430

    - Which metric was most informative?
        -- recall,because it considers False Negatives :

         Recall    = True Positives (TP)/ True Positives (TP) + False Negatives (FN)

        precision  = True Positives (TP)/ True Positives (TP) + False Positives (FP)
​ 
# in one view : 

K-Nearest Neighbors:
    56650     1
       24     71
Logistic Regression:
    56642     9
       40     55
Decision Tree:
    56645     6
       35     60


    - How did class imbalance affect the results?
        -- it caused the predictions lean towards(bias) legit class(major class) and lowered the recall while accuracy was very high
        -- higher chance of failure in predicting fraud class. -> decrease in recall

    - What was the trade-off between False Positives and False Negatives?
        -- as we change threshold to get higher recall(higher chance of predicting frauds) we also increasing the chance of false labeling 
            legitemit transactions as fraudulent, leading to dissatisfactory user experience.



### Experiments : 
 
  # KNN scaling:

  - Why is KNN sensitive to scaling?
    -- because it is distance based, and features might have more effect depending on metrics they are valued in.
  - Why is Decision Tree less sensitive?
    -- because it creates leaves based on grouping decisions leading to pure leaves.

  # Dec-tree hyper-parameter analysis:
    # on 12 feature data

            dt_None	      dt_2	       dt_5	     dt_10

accuracy	0.999154	0.999260	0.999260	0.999436
precision	0.694737	0.694737	0.631579	0.705263
recall	    0.776471	0.835443	0.895522	0.943662
f1	        0.733333	0.758621	0.740741	0.807229

   # on full data

    	    dt_None	      dt_2	       dt_5	     dt_10

accuracy	0.999013	0.999260	0.999366	0.999330
precision	0.673684	0.694737	0.705263	0.684211
recall	    0.719101	0.835443	0.893333	0.890411
f1	        0.695652	0.758621	0.788235	0.773810

  - Did overfitting occur?
    -- yes, although accuracy is near 100 we have much lower recall,precision and f1 scores.

  - Which value provides the best balance?
    -- with depth=5 we have optimum f1 scores and maximum precision and recall.

  # thresholds: 0.3 , 0.5 , 0.7

  - What happens to Recall when the threshold decreases?    
        - decrease 
  - What happens to Precision?
        - increase
  - Which threshold would you recommend for a fraud detection system?
        - although we losing precision , recall is more important and we can see that f1 score
           witch represents balance in prec/recall hardly changes.
           ## so 0.3 seems reasonable threshold for this situation(class-imbalanced and massive cost in FN)

  - What trade-off does your chosen threshold create?
## threshold = 0.3
dt_full :               precision    recall  f1-score   

                             0.70      0.69      0.70      

 dt_12 :               precision    recall  f1-score   

                             0.79      0.69      0.74     

knn_full :               precision    recall  f1-score  

                             0.91      0.76      0.83      

knn_12 :               precision    recall  f1-score   

                             0.94      0.76      0.84       


log_full :               precision    recall  f1-score   

                            0.84      0.64      0.73        

log_12 :               precision    recall  f1-score   

                            0.83      0.61      0.70      


## threshold = 0.5

dt_full :               precision    recall  f1-score  
 
                            0.70      0.69      0.70       

dt_12 :                 precision    recall  f1-score   

                            0.79      0.69      0.74       

knn_full :               precision    recall  f1-score   

                            0.96      0.68      0.80      

knn_12 :               precision    recall  f1-score   

                            0.99      0.75      0.85        

log_full :               precision    recall  f1-score  

                            0.85      0.58      0.69      

log_12 :               precision    recall  f1-score   

                            0.86      0.58      0.69        


## threshold = 0.7

dt_full :               precision    recall  f1-score   

                          0.70      0.69      0.70        

dt_12 :               precision    recall  f1-score   

                           0.79      0.69      0.74        

knn_full :               precision    recall  f1-score  

                           0.98      0.63      0.77        

knn_12 :               precision    recall  f1-score   

                           0.99      0.69      0.81        

log_full :               precision    recall  f1-score   

                           0.84      0.52      0.64        

log_12 :               precision    recall  f1-score   

                           0.85      0.53      0.65       



### Final model selection:
    1. Select one final model.
    2. Select an appropriate classification threshold.
    3. Explain your decisions.

    Your explanation should consider:

    - Precision
    - Recall
    - F1-score
    - Confusion Matrix
    - Cross-validation results
    - Class imbalance
    - Overfitting behavior
    - False Positive / False Negative trade-off
    - Problem requirements

### 8. Running Instructions

Explain:

* Installation
* Training
* Prediction

### 9. Reflections

# Question 1

Why is Accuracy a misleading metric for this dataset?
    -- accuracy shows the percentage of correctly labeled predictions,although it is an important metric in class-imabalanced data like fraud-detection its most likely to be a high percent due to rarity of a class wont lead to meaningful lowering of this metric.
---

# Question 2

What is the trade-off between detecting more fraudulent transactions and generating more false alarms?
    -- while false alarms are to be minimized the true cost lies within not being able to detect fraud. so in order to minimize inability 
     to detect fraud we will see increase in false alarms leading to customer dissatissfaction. it is a trade off between losing money and customer trust or decrease in user experience quality.both can lead to losing customer but inability to detect fraud will surely lead 
     losing customer while false alarms may lead to losing customer. at the end the goal is a kind of balance that will prevent losing customers.

---

# Question 3

If you had one additional week, what would you improve in your fraud detection system?
    -- training with more sofisticated models to detect not only frauds but also relying on the model to choose important features and 
     detect non_linear and more complex patterns witch can lead to better fraud detection.
