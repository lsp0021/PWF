from .base import commen, data, model, test, train

model.heads['ct_hm'] = 1


class config(object):
    commen = commen
    data = data
    model = model
    train = train
    test = test
