import numpy as np


def fk(theta, lengths):
    t1,t2,t3=theta
    l1,l2,l3=lengths
    # x and y coordinates of tip point represented using three links of different length and angles
    x=l1*np.cos(t1) + l2*np.cos(t1+t2) + l3*np.cos(t1+t2+t3)
    y=l1*np.sin(t1) + l2*np.sin(t1+t2) + l3*np.sin(t1+t2+t3)

    return np.array([x,y])

def jacobian(theta, lengths):
    t1,t2,t3=theta
    l1,l2,l3=lengths

    s1, s12, s123= np.sin(t1), np.sin(t1+t2), np.sin(t1+t2+t3)
    c1, c12, c123= np.cos(t1), np.cos(t1+t2), np.cos(t1+t2+t3)

    #Basically constructing the jacobian matrix after derivation
    J=np.array([
        [-l1*s1 - l2*s12 -l3*s123, -l2*s12 -l3*s123, -l3*s123],
        [l1*c1 + l2*c12 + l3*c123, l2*c12 + l3*c123, l3*c123],
    ])

    return J