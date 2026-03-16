import h5py
import torch
import numpy as np
from sklearn.model_selection import train_test_split

def setup_seed():
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def balance_data(x, y, t):
    n = np.sum(1-y) # 负样本数量
    m = np.sum(y)   # 正样本数量
    p_p = min(n*t/m, 1)   # 正样本通过率
    p_n = min(m/t/n, 1)   # 负样本通过率
    x = x.squeeze()
    Pic = np.zeros((1, x.shape[1], x.shape[2]))
    label = np.zeros(1)
    Pic[0,:,:] = x[0,:,:]
    label[0] = y[0]
    for i in range(1,y.shape[0]):
        tmp_1 = np.zeros((1, x.shape[1], x.shape[2]))
        tmp_2 = np.zeros(1)
        tmp_1[0,:,:] = x[i,:,:]
        tmp_2[0] = y[i]
        if y[i] == 1:
            if np.random.binomial(1, p_p):
                Pic = np.concatenate((Pic, tmp_1), axis=0)
                label = np.concatenate((label, tmp_2), axis=0)
            else:
                continue
        else:
            if np.random.binomial(1, p_n):
                Pic = np.concatenate((Pic, tmp_1), axis=0)
                label = np.concatenate((label, tmp_2), axis=0)
            else:
                continue

    return Pic, label

def view_data(label):
    a = len(label)
    print('数据总数为:%s' % (a))
    b = int(np.sum(label))
    print('同步状态数量:非同步状态=%s:%s\t[%.4f:1]' % (b, a-b, b/(a-b)))
    print('数据实例:', np.random.choice(label, 10))

def load_data(data_dir, input_dim, step, node_num, balance, mode, start, test_size=None):
    setup_seed()
    print('########### Loading Data #############')
    if mode == 'train':
        my_data = h5py.File(data_dir+'train.h5', 'r')
        Pic_train = my_data['Pic'][()][:, start:start+input_dim*step:step, -node_num:]
        Label_train = my_data['label'][()]
        my_data.close()

        Pic_train, Pic_test_1, Label_train, Label_test_1 = train_test_split(Pic_train, Label_train, test_size=0.1, random_state=0)
        Pic_train, Pic_val, Label_train, Label_val = train_test_split(Pic_train, Label_train, test_size=0.1, random_state=0)

        my_data = h5py.File(data_dir+'val.h5', 'r')
        Pic_test_2 = my_data['Pic'][()][:, start:start+input_dim*step:step, -node_num:]
        Label_test_2 = my_data['label'][()]
        my_data.close()

        if balance != 0:
            Pic_train, Label_train = balance_data(Pic_train, Label_train, balance)
            Pic_val, Label_val = balance_data(Pic_val, Label_val, balance)
            Pic_test_1, Label_test_1 = balance_data(Pic_test_1, Label_test_1, balance)
            Pic_test_2, Label_test_2 = balance_data(Pic_test_2, Label_test_2, balance)

        view_data(Label_train)
        print(Pic_train.shape)
        view_data(Label_val)
        print(Pic_val.shape)
        view_data(Label_test_1)
        print(Pic_test_1.shape)
        view_data(Label_test_2)
        print(Pic_test_2.shape)

        Pic_train = torch.from_numpy(Pic_train).to(torch.float32)
        Label_train = torch.from_numpy(Label_train).to(torch.long)
        Pic_val = torch.from_numpy(Pic_val).to(torch.float32)
        Label_val = torch.from_numpy(Label_val).to(torch.long)

        Pic_test_1 = torch.from_numpy(Pic_test_1).to(torch.float32)
        Label_test_1 = torch.from_numpy(Label_test_1).to(torch.long)
        Pic_test_2 = torch.from_numpy(Pic_test_2).to(torch.float32)
        Label_test_2 = torch.from_numpy(Label_test_2).to(torch.long)

        train_set = torch.utils.data.TensorDataset(Pic_train, Label_train)
        val_set = torch.utils.data.TensorDataset(Pic_val, Label_val)
        test_set_1 = torch.utils.data.TensorDataset(Pic_test_1, Label_test_1)
        test_set_2 = torch.utils.data.TensorDataset(Pic_test_2, Label_test_2)

        return train_set, val_set, test_set_1, test_set_2
    
    elif mode == 'transfor':
        my_data = h5py.File(data_dir+'val.h5', 'r')
        Data = my_data['Pic'][()][:, start:start+input_dim*step:step, -node_num:]
        Label = my_data['label'][()]
        my_data.close()

        if balance != 0:
            Data, Label = balance_data(Data, Label, balance)

        x_train, x_val, y_train, y_val = train_test_split(Data, Label, test_size=test_size, random_state=0)

        view_data(y_train)
        print(y_train.shape)
        view_data(y_val)
        print(y_val.shape)

        x_train = torch.from_numpy(x_train).to(torch.float32)
        y_train = torch.from_numpy(y_train).to(torch.long)
        x_val = torch.from_numpy(x_val).to(torch.float32)
        y_val = torch.from_numpy(y_val).to(torch.long)

        train_set = torch.utils.data.TensorDataset(x_train, y_train)
        valid_set = torch.utils.data.TensorDataset(x_val, y_val)

        return train_set, valid_set

    else:
        my_data = h5py.File(data_dir+'val.h5', 'r')
        Pic_test_2 = my_data['Pic'][()][:, start:start+input_dim*step:step, -node_num:]
        Label_test_2 = my_data['label'][()]
        my_data.close()

        if balance != 0:
            Pic_test_2, Label_test_2 = balance_data(Pic_test_2, Label_test_2, balance)

        view_data(Label_test_2)
        print(Pic_test_2.shape)

        Pic_test_2 = torch.from_numpy(Pic_test_2).to(torch.float32)
        Label_test_2 = torch.from_numpy(Label_test_2).to(torch.long)

        test_set_2 = torch.utils.data.TensorDataset(Pic_test_2, Label_test_2)

        return test_set_2