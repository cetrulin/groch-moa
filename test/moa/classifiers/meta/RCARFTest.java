/*
 *    RCARFTest.java
 *
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
package moa.classifiers.meta;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;
import moa.capabilities.Capability;
import moa.classifiers.core.driftdetection.EvolvingADWINChangeDetector;
import moa.core.InstanceExample;
import moa.core.Utils;
import moa.evaluation.RCARFWindowClassificationPerformanceEvaluator;
import moa.streams.generators.AgrawalGenerator;
import org.junit.Test;

/**
 * Unit tests for {@link RCARF}, {@link EvolvingRCARF},
 * {@link AdaptiveRandomForestNoBagging}, and {@link EvolvingADWINChangeDetector}.
 */
public class RCARFTest {

    private static Instance[] generateRecurringAgrawal(int totalInstances, int segmentLength) {
        AgrawalGenerator f1 = new AgrawalGenerator();
        f1.functionOption.setValue(1);
        f1.instanceRandomSeedOption.setValue(11);
        f1.prepareForUse();

        AgrawalGenerator f3 = new AgrawalGenerator();
        f3.functionOption.setValue(3);
        f3.instanceRandomSeedOption.setValue(29);
        f3.prepareForUse();

        Instance[] stream = new Instance[totalInstances];
        for (int i = 0; i < totalInstances; i++) {
            boolean firstConcept = ((i / segmentLength) % 2) == 0;
            stream[i] = (firstConcept ? f1 : f3).nextInstance().getData().copy();
        }
        return stream;
    }

    @Test
    public void testEvolvingAdwinDetectorDeltaAndReset() {
        EvolvingADWINChangeDetector detector = new EvolvingADWINChangeDetector(0.01);
        assertEquals(0.01, detector.getDelta(), 1e-12);
        detector.setDelta(0.05);
        assertEquals(0.05, detector.getDelta(), 1e-12);

        boolean detected = false;
        boolean clearedAfterDetection = false;
        for (int i = 0; i < 200; i++) {
            detector.input(0.0);
        }
        for (int i = 0; i < 200; i++) {
            detector.input(1.0);
            if (detector.getChange()) {
                detected = true;
            } else if (detected) {
                clearedAfterDetection = true;
            }
        }
        assertTrue("Expected ADWIN to signal drift after step shift", detected);
        assertTrue("Expected change flag to clear on subsequent steps", clearedAfterDetection);

        detector.resetLearning();
        assertFalse("Expected resetLearning to clear change flag", detector.getChange());
    }

    @Test
    public void testDynamicWindowEvaluatorPreservesModelsAndHandlesLargeWindows() {
        Instance[] data = generateRecurringAgrawal(400, 200);
        RCARFWindowClassificationPerformanceEvaluator ev =
                new RCARFWindowClassificationPerformanceEvaluator(130, 2, 5, 0.15, 0.65, true, 0, 0, "test");
        ev.reset();
        ev.addModel(1, 0.15, 128);

        int numClasses = data[0].numClasses();
        double[] correctVote = new double[numClasses];
        correctVote[(int) data[0].classValue()] = 1.0;

        ev.addResult(new InstanceExample(data[0]), correctVote);
        assertTrue("First addResult must preserve all pre-registered indices", ev.containsIndex(0) && ev.containsIndex(1));
        assertEquals("Expected window growth when error (0.0) <= priorError (0.15)", 132, ev.getWindowSize(0));
        assertEquals("Expected non-zero totalWeightObserved", 1.0, ev.getTotalWeightObserved(), 1e-12);
        assertEquals(1.0, ev.getPerformanceMeasurements()[0].getValue(), 1e-12);

        Instance weightedInst = data[0].copy();
        weightedInst.setWeight(4.0);
        ev.addResult(new InstanceExample(weightedInst), correctVote);
        assertEquals(5.0, ev.getTotalWeightObserved(), 1e-12);
        assertTrue("Weighted instance accuracy must remain <= 1.0", ev.getFractionCorrectlyClassified(0) <= 1.0);
        assertTrue("Weighted instance error must remain >= 0.0", ev.getFractionIncorrectlyClassified(0) >= 0.0);

        // Feed >135 wrong predictions so window sizes > 127 shrink via Integer.equals rather than reference ==.
        double[] wrongVote = new double[numClasses];
        wrongVote[1 - (int) data[0].classValue()] = 1.0;
        for (int i = 1; i < 160; i++) {
            double[] v = new double[numClasses];
            v[1 - (int) data[i].classValue()] = 1.0;
            ev.addResult(new InstanceExample(data[i]), v);
        }
        assertTrue("Expected window to shrink below 132 under sustained high error", ev.getWindowSize(0) < 132);
    }

    @Test
    public void testRCARFRecurringRetrievalLufoCopyAndLogging() throws Exception {
        Instance[] stream = generateRecurringAgrawal(3200, 800);
        InstancesHeader header = new InstancesHeader(stream[0].dataset());

        File logFile = File.createTempFile("rcarf_events_", ".csv");
        logFile.deleteOnExit();

        RCARF learner = new RCARF();
        learner.ensembleSizeOption.setValue(4);
        learner.numberOfJobsOption.setValue(1);
        learner.driftDecisionMechanismOption.setValue(2);
        learner.maxConceptHistorySizeOption.setValue(3);
        learner.resizeAllWindowsOption.set();
        learner.rememberConceptWindowOption.set();
        learner.warningDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.02");
        learner.driftDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.005");
        learner.eventsLogFileOption.setValue(logFile.getAbsolutePath());
        learner.setModelContext(header);
        learner.prepareForUse();
        learner.resetLearning();

        assertTrue(learner.defineImmutableCapabilities().hasCapability(Capability.VIEW_STANDARD));
        assertTrue(learner.defineImmutableCapabilities().hasCapability(Capability.VIEW_LITE));

        int correct = 0;
        for (Instance inst : stream) {
            double[] votes = learner.getVotesForInstance(inst);
            if (Utils.maxIndex(votes) == (int) inst.classValue()) {
                correct++;
            }
            learner.trainOnInstance(inst);
        }
        double acc = 100.0 * correct / stream.length;
        assertTrue("Expected RCARF accuracy above 60%, got " + acc, acc > 60.0);
        assertTrue(
                "Expected LUFO cap <= 3 in ConceptHistory",
                learner.conceptHistory.historyList.size() <= 3);

        List<String> logLines = Files.readAllLines(logFile.toPath(), StandardCharsets.UTF_8);
        assertTrue("Expected header plus warning/drift events in log", logLines.size() > 2);
        assertTrue("Expected model telemetry measurements", learner.getModelMeasurements().length >= 4);
        StringBuilder desc = new StringBuilder();
        learner.getModelDescription(desc, 0);
        assertTrue("Expected non-empty RCARF description", desc.toString().contains("RCARF"));

        RCARF cloned = (RCARF) learner.copy();
        assertNotNull(cloned);
        double[] clonedVotes = cloned.getVotesForInstance(stream[0]);
        assertEquals(stream[0].numClasses(), clonedVotes.length);
    }

    @Test
    public void testPerInstanceConceptHistoryIsolationAndMultithreading() {
        Instance[] stream = generateRecurringAgrawal(1200, 400);
        InstancesHeader header = new InstancesHeader(stream[0].dataset());

        RCARF first = new RCARF();
        RCARF second = new RCARF();
        first.ensembleSizeOption.setValue(8);
        first.numberOfJobsOption.setValue(4);
        first.warningDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.05");
        first.driftDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.02");

        second.ensembleSizeOption.setValue(4);
        second.numberOfJobsOption.setValue(1);
        second.disableRecurringDriftDetectionOption.set();

        for (RCARF r : new RCARF[] {first, second}) {
            r.setModelContext(header);
            r.prepareForUse();
            r.resetLearning();
        }

        for (Instance inst : stream) {
            first.getVotesForInstance(inst);
            first.trainOnInstance(inst);
            second.getVotesForInstance(inst);
            second.trainOnInstance(inst);
        }
        assertNotNull(first.conceptHistory);
        assertTrue(second.conceptHistory == null);
        // Switching -j from 4 down to 1 must shut down worker pool cleanly and continue single-threaded.
        first.numberOfJobsOption.setValue(1);
        first.trainOnInstance(stream[0]);
        first.closeResources();
        second.closeResources();
    }

    @Test
    public void testEvolvingRCARFAndARFNoBaggingSmallEnsemblesAndCopy() {
        Instance[] stream = generateRecurringAgrawal(1600, 400);
        InstancesHeader header = new InstancesHeader(stream[0].dataset());

        EvolvingRCARF evolving = new EvolvingRCARF();
        evolving.ensembleSizeOption.setValue(3);
        evolving.numberOfJobsOption.setValue(1);
        evolving.maxConceptHistorySizeOption.setValue(4);
        evolving.setModelContext(header);
        evolving.prepareForUse();
        evolving.resetLearning();

        AdaptiveRandomForestNoBagging noBag = new AdaptiveRandomForestNoBagging();
        noBag.ensembleSizeOption.setValue(3);
        noBag.setModelContext(header);
        noBag.prepareForUse();
        noBag.resetLearning();

        int correctEv = 0;
        int correctNb = 0;
        for (Instance inst : stream) {
            if (Utils.maxIndex(evolving.getVotesForInstance(inst)) == (int) inst.classValue()) {
                correctEv++;
            }
            evolving.trainOnInstance(inst);

            if (Utils.maxIndex(noBag.getVotesForInstance(inst)) == (int) inst.classValue()) {
                correctNb++;
            }
            noBag.trainOnInstance(inst);
        }

        assertTrue("Expected EvolvingRCARF accuracy > 58%", (100.0 * correctEv / stream.length) > 58.0);
        assertTrue("Expected ARFNoBagging accuracy > 58%", (100.0 * correctNb / stream.length) > 58.0);
        assertNotNull(evolving.copy());
        assertNotNull(noBag.copy());
    }
}
