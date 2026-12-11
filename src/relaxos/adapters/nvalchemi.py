from nvalchemi.models.chgnet_frechet import CHGNetFrechet as Original
from ..client import LeaseClient

class CHGNetFrechet(Original):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.lease_manager=LeaseClient();original=self.model.predict_graph
        self.model.predict_graph=lambda graphs,*a,**k:self.lease_manager.evaluate(original,graphs,*a,**k)
