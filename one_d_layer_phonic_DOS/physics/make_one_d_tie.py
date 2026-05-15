import numpy as np
from numpy import random
import scipy

_print = print
def print(*args,**kwargs):
    if __name__ == '__main__':
        return _print(*args,**kwargs)
    else:
        None

def get_mech_matrix(m:int,k=[1]*32):
    '''
    m: 一维原子序列长度，默认10个随机数。
    k: 最近邻力常数序列,目前只使用全1。
    '''

    dynamic_matrix = np.zeros((m,m))

    m_l = random.choice([1.,2.],size=m,p=[0.5,0.5]) if isinstance(m,int) else m
    # 构建动力学矩阵
    for i in range(m):
        dynamic_matrix[i,i] = 2*k[i]/m_l[i]
        if i+1 < m:
            dynamic_matrix[i,i+1] = -k[i]/np.sqrt(m_l[i]*m_l[i+1])
        if i-1 >=0 :
            dynamic_matrix[i,i-1] = -k[i]/np.sqrt(m_l[i]*m_l[i-1])
    return dynamic_matrix,m_l



def find_w(dynamic_matrix):

    w2=scipy.linalg.eigvals(dynamic_matrix)
    print(w2)
    return np.real(np.sqrt(w2))

def get_dos(eigenvalues,n_bin):
    hist, bin_edges = np.histogram(eigenvalues, bins=n_bin)
    bin_width = bin_edges[1] - bin_edges[0]
    dos = hist / (len(eigenvalues) * bin_width)
    omega_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return omega_centers, dos








