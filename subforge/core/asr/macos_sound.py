"""Run Apple's on-device sound classifier on a bounded, unmodified audio clip."""

# PyObjC resolves framework classes and constants dynamically from Objective-C metadata.
# pyright: reportAttributeAccessIssue=false

import objc
import SoundAnalysis
from Foundation import NSURL, NSObject


class SubForgeSoundObserver(NSObject, protocols=[objc.protocolNamed("SNResultsObserving")]):
    def request_didProduceResult_(self, request, result):
        start, duration = result.timeRange()
        scores = {c.identifier(): c.confidence() for c in result.classifications()}
        self.frames.append(
            (
                start[0] / start[1],
                duration[0] / duration[1],
                scores["laughter"],
                scores["speech"],
            )
        )

    def request_didFailWithError_(self, request, error):
        self.error = str(error)

    def requestDidComplete_(self, request):
        self.complete = True


def classify_laughter(path):
    with objc.autorelease_pool():
        analyzer, error = SoundAnalysis.SNAudioFileAnalyzer.alloc().initWithURL_error_(
            NSURL.fileURLWithPath_(str(path)), None
        )
        if error or analyzer is None:
            raise RuntimeError(str(error))
        request, error = (
            SoundAnalysis.SNClassifySoundRequest.alloc().initWithClassifierIdentifier_error_(
                SoundAnalysis.SNClassifierIdentifierVersion1, None
            )
        )
        if error or request is None:
            raise RuntimeError(str(error))
        request.setWindowDuration_((1, 1, 1, 0))  # CMTime: one second, valid
        request.setOverlapFactor_(0.75)
        observer = SubForgeSoundObserver.new()
        observer.frames = []
        observer.error = None
        observer.complete = False
        added, error = analyzer.addRequest_withObserver_error_(request, observer, None)
        if not added:
            raise RuntimeError(str(error))
        analyzer.analyze()
        if observer.error or not observer.complete:
            raise RuntimeError(observer.error or "Incomplete sound classification")
        return observer.frames
