import pickle

pickle_file = 'data.pickle'
data_dict = pickle.load(open(pickle_file, 'rb'))

print(data_dict.keys())
print(data_dict)