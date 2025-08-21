import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import sklearn.metrics as skl

def pad_sequences(data_list):
    """Pad all sequences to the same length"""
    max_length = max(len(sample) for sample in data_list)
    padded_data = []
    
    for sample in data_list:
        sample_array = np.array(sample)
        if len(sample_array) < max_length:
            # Pad with zeros
            padding = np.zeros(max_length - len(sample_array))
            padded_sample = np.concatenate([sample_array, padding])
        else:
            padded_sample = sample_array
        padded_data.append(padded_sample)
    
    return np.array(padded_data)

pickle_file = 'data.pickle'
data_dict = pickle.load(open(pickle_file, 'rb'))

data = pad_sequences(data_dict['data'])
labels = np.asarray(data_dict['labels'])

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

score = skl.accuracy_score(y_predict, y_test)

print(f'Accuracy: {score*100}%')

f = open('model.pickle', 'wb')
pickle.dump({'model': model}, f)
f.close()