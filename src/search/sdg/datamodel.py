import importlib.resources
from typing import Annotated
from enum import StrEnum
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator
import pandas as pd


class AdmissionType(StrEnum):
    ELECTIVE = "ELECTIVE"
    EMERGENCY = "EMERGENCY"
    NEWBORN = "NEWBORN"
    URGENT = "URGENT"


class Location(StrEnum):
    INFO_NOT_AVAILABLE = "** INFO NOT AVAILABLE **"
    CLINIC_REFERRAL_PREMATURE = "CLINIC REFERRAL/PREMATURE"
    DEAD_EXPIRED = "DEAD/EXPIRED"
    DISC_TRAN_CANCER_CHLDRN_H = "DISC-TRAN CANCER/CHLDRN H"
    DISC_TRAN_TO_FEDERAL_HC = "DISC-TRAN TO FEDERAL HC"
    DISCH_TRAN_TO_PSYCH_HOSP = "DISCH-TRAN TO PSYCH HOSP"
    EMERGENCY_ROOM_ADMIT = "EMERGENCY ROOM ADMIT"
    HMO_REFERRAL_SICK = "HMO REFERRAL/SICK"
    HOME_HEALTH_CARE = "HOME HEALTH CARE"
    HOME_WITH_HOME_IV_PROVIDR = "HOME WITH HOME IV PROVIDR"
    HOME = "HOME"
    HOSPICE_HOME = "HOSPICE-HOME"
    HOSPICE_MEDICAL_FACILITY = "HOSPICE-MEDICAL FACILITY"
    ICF = "ICF"
    LEFT_AGAINST_MEDICAL_ADVI = "LEFT AGAINST MEDICAL ADVI"
    LONG_TERM_CARE_HOSPITAL = "LONG TERM CARE HOSPITAL"
    OTHER_FACILITY = "OTHER FACILITY"
    PHYS_REFERRAL_NORMAL_DELI = "PHYS REFERRAL/NORMAL DELI"
    REHAB_DISTINCT_PART_HOSP = "REHAB/DISTINCT PART HOSP"
    SHORT_TERM_HOSPITAL = "SHORT TERM HOSPITAL"
    SNF_MEDICAID_ONLY_CERTIF = "SNF-MEDICAID ONLY CERTIF"
    SNF = "SNF"
    TRANSFER_FROM_HOSP_EXTRAM = "TRANSFER FROM HOSP/EXTRAM"
    TRANSFER_FROM_OTHER_HEALT = "TRANSFER FROM OTHER HEALT"
    TRANSFER_FROM_SKILLED_NUR = "TRANSFER FROM SKILLED NUR"
    TRSF_WITHIN_THIS_FACILITY = "TRSF WITHIN THIS FACILITY"


class Language(StrEnum):
    ALBA = "ALBA"
    AMER = "AMER"
    ARAB = "ARAB"
    BENG = "BENG"
    CAMB = "CAMB"
    CANT = "CANT"
    CAPE = "CAPE"
    ENGL = "ENGL"
    ETHI = "ETHI"
    FREN = "FREN"
    GERM = "GERM"
    GREE = "GREE"
    HAIT = "HAIT"
    HIND = "HIND"
    ITAL = "ITAL"
    JAPA = "JAPA"
    KORE = "KORE"
    LAOT = "LAOT"
    MAND = "MAND"
    PERS = "PERS"
    POLI = "POLI"
    PORT = "PORT"
    PTUN = "PTUN"
    RUSS = "RUSS"
    SERB = "SERB"
    SOMA = "SOMA"
    SPAN = "SPAN"
    TAGA = "TAGA"
    THAI = "THAI"
    TURK = "TURK"
    URDU = "URDU"
    VIET = "VIET"


class Religion(StrEnum):
    SEVENTH_DAY_ADVENTIST = "7TH DAY ADVENTIST"
    BAPTIST = "BAPTIST"
    BUDDHIST = "BUDDHIST"
    CATHOLIC = "CATHOLIC"
    CHRISTIAN_SCIENTIST = "CHRISTIAN SCIENTIST"
    EPISCOPALIAN = "EPISCOPALIAN"
    GREEK_ORTHODOX = "GREEK ORTHODOX"
    HEBREW = "HEBREW"
    HINDU = "HINDU"
    JEHOVAH_S_WITNESS = "JEHOVAH'S WITNESS"
    JEWISH = "JEWISH"
    LUTHERAN = "LUTHERAN"
    METHODIST = "METHODIST"
    MUSLIM = "MUSLIM"
    NOT_SPECIFIED = "NOT SPECIFIED"
    OTHER = "OTHER"
    PROTESTANT_QUAKER = "PROTESTANT QUAKER"
    ROMANIAN_EAST_ORTH = "ROMANIAN EAST. ORTH"
    UNITARIAN_UNIVERSALIST = "UNITARIAN-UNIVERSALIST"
    UNOBTAINABLE = "UNOBTAINABLE"


class MaritalStatus(StrEnum):
    DIVORCED = "DIVORCED"
    LIFE_PARTNER = "LIFE PARTNER"
    MARITAL_STATUS = "MARITAL_STATUS"
    MARRIED = "MARRIED"
    SEPARATED = "SEPARATED"
    SINGLE = "SINGLE"
    UNKNOWN = "UNKNOWN (DEFAULT)"
    WIDOWED = "WIDOWED"


class Ethnicity(StrEnum):
    AMERICANINDIAN_ALASKANATIVEFEDERALLYRECOGNIZEDTRIBE = "AMERICAN INDIAN/ALASKA NATIVE FEDERALLY RECOGNIZED TRIBE"
    AMERICANINDIAN_ALASKANATIVE = "AMERICAN INDIAN/ALASKA NATIVE"
    ASIAN_ASIANINDIAN = "ASIAN - ASIAN INDIAN"
    ASIAN_CAMBODIAN = "ASIAN - CAMBODIAN"
    ASIAN_CHINESE = "ASIAN - CHINESE"
    ASIAN_FILIPINO = "ASIAN - FILIPINO"
    ASIAN_JAPANESE = "ASIAN - JAPANESE"
    ASIAN_KOREAN = "ASIAN - KOREAN"
    ASIAN_OTHER = "ASIAN - OTHER"
    ASIAN_THAI = "ASIAN - THAI"
    ASIAN_VIETNAMESE = "ASIAN - VIETNAMESE"
    ASIAN = "ASIAN"
    BLACK_AFRICANAMERICAN = "BLACK/AFRICAN AMERICAN"
    BLACK_AFRICAN = "BLACK/AFRICAN"
    BLACK_CAPEVERDEAN = "BLACK/CAPE VERDEAN"
    BLACK_HAITIAN = "BLACK/HAITIAN"
    CARIBBEANISLAND = "CARIBBEAN ISLAND"
    ETHNICITY = "ETHNICITY"
    HISPANICORLATINO = "HISPANIC OR LATINO"
    HISPANIC_LATINO_CENTRALAMERICAN_OTHER = "HISPANIC/LATINO - CENTRAL AMERICAN (OTHER)"
    HISPANIC_LATINO_COLOMBIAN = "HISPANIC/LATINO - COLOMBIAN"
    HISPANIC_LATINO_CUBAN = "HISPANIC/LATINO - CUBAN"
    HISPANIC_LATINO_DOMINICAN = "HISPANIC/LATINO - DOMINICAN"
    HISPANIC_LATINO_GUATEMALAN = "HISPANIC/LATINO - GUATEMALAN"
    HISPANIC_LATINO_HONDURAN = "HISPANIC/LATINO - HONDURAN"
    HISPANIC_LATINO_MEXICAN = "HISPANIC/LATINO - MEXICAN"
    HISPANIC_LATINO_PUERTORICAN = "HISPANIC/LATINO - PUERTO RICAN"
    HISPANIC_LATINO_SALVADORAN = "HISPANIC/LATINO - SALVADORAN"
    MIDDLEEASTERN = "MIDDLE EASTERN"
    MULTIRACEETHNICITY = "MULTI RACE ETHNICITY"
    NATIVEHAWAIIANOROTHERPACIFICISLANDER = "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER"
    OTHER = "OTHER"
    PATIENTDECLINEDTOANSWER = "PATIENT DECLINED TO ANSWER"
    PORTUGUESE = "PORTUGUESE"
    SOUTHAMERICAN = "SOUTH AMERICAN"
    UNABLETOOBTAIN = "UNABLE TO OBTAIN"
    UNKNOWN_NOTSPECIFIED = "UNKNOWN/NOT SPECIFIED"
    WHITE_BRAZILIAN = "WHITE - BRAZILIAN"
    WHITE_EASTERNEUROPEAN = "WHITE - EASTERN EUROPEAN"
    WHITE_OTHEREUROPEAN = "WHITE - OTHER EUROPEAN"
    WHITE_RUSSIAN = "WHITE - RUSSIAN"
    WHITE = "WHITE"


class LabElement(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: int
    label: str
    fluid: str
    category: str
    LOINC_CODE: str


def load_valid_lab_elements() -> set[LabElement]:
    with (importlib.resources.files(__package__) / "data" / "MIMIC-III" / "D_LABITEMS.csv").open() as d_labitem:
        data = pd.read_csv(d_labitem)

    return set(
        LabElement(
            item_id=element["ITEMID"],
            label=element["LABEL"],
            fluid=element["FLUID"],
            category=element["CATEGORY"],
            LOINC_CODE=str(element["LOINC_CODE"]),
        )
        for _, element in data.iterrows()
    )


valid_lab_element: set[LabElement] = load_valid_lab_elements()


class LabEvent(BaseModel):
    """
      This class encapsulates laboratory test data, including the patient reference,
    the specific test performed, measurement details, and temporal information.

        subject (str): The unique identifier of the patient/subject associated with this lab event.
        hospital_admission (str | None): The unique identifier of the hospital admission during which
            this lab event occurred. Optional; may be None for outpatient or non-admission-linked events.
        item (LabElement): The specific laboratory element or test type (e.g., blood glucose, hemoglobin).
            Must be a valid LabElement as defined in the valid_lab_element registry.
        chart_time (datetime): The timestamp indicating when the laboratory test was performed or
            the result was recorded in the system.
        value (str | float): The measured or calculated result value of the laboratory test.
            Can be numeric or string-based depending on the test type.
        value_unit (str): The unit of measurement associated with the value (e.g., 'mg/dL', 'mmol/L', 'g/dL').

    Raises:
        ValueError: If the provided lab element (item) is not in the valid_lab_element registry.
    """

    subject: str
    hospital_admission: str | None = None
    item: LabElement
    chart_time: datetime
    value: str | float
    value_unit: str

    @field_validator("item")
    @classmethod
    def item_validator(cls, v: LabElement) -> LabElement:
        if v not in valid_lab_element:
            raise ValueError("Not a valid LabElement")
        return v


def load_valid_icd_9_cm() -> set[str]:
    with (importlib.resources.files(__package__) / "data" / "MIMIC-III" / "PROCEDURES_ICD.csv").open() as procedures:
        data = pd.read_csv(procedures)

    return set(element["ICD9_CODE"] for _, element in data.iterrows())


valid_icd_9_cm: set[str] = load_valid_icd_9_cm()


class ProcedureEvent(BaseModel):
    """
    Represents a medical procedure event associated with a hospital admission.

    This model captures details about a clinical procedure including its sequencing
    within an admission and its standardized medical coding.

    Attributes:
        subject (str): The unique identifier of the patient or subject undergoing the procedure.
        hospital_admission (str | None): The unique identifier of the hospital admission during which
            the procedure occurred. Optional if procedure is not tied to a formal admission.
        sequence (int): The position of this procedure within the hospital admission.
            1 indicates the primary/principal procedure, while higher numbers (2, 3, ...)
            indicate secondary procedures performed during the same admission.
        ICD9_CODE (str): The standardized ICD-9-CM procedure code identifying the type of procedure.
            Must be a valid ICD-9-CM code (e.g., "39.61" for hemodialysis).
            Invalid codes will raise a ValueError during validation.

    Raises:
        ValueError: If the provided ICD9_CODE is not recognized as a valid ICD-9-CM procedure code.
    """

    subject: str
    hospital_admission: str | None = None
    sequence: Annotated[
        int,
        Field(description="Sequence of the procedure within that admissin( 1 == primary procedure, higher numbers are secondary)."),
    ]
    ICD9_CODE: Annotated[str, Field(description='ICD-9-CM procedure code (e.g., "39.61" for hemodialisis).')]

    @field_validator("ICD9_CODE")
    @classmethod
    def icd_9_validator(cls, v: str) -> str:
        if v not in valid_icd_9_cm:
            raise ValueError("Not a valid ICD-9-CM code")
        return v


class AdmissionEvent(BaseModel):
    """
    Represents a hospital admission event with associated patient and clinical information.

    Attributes:
        subject (str): Unique identifier for the patient.
        hospital_admission (str): Unique identifier for the hospital admission record.
        admission_time (datetime): The date and time when the patient was admitted.
        death_time (datetime | None): The date and time of patient death, if applicable. None if patient survived.
        discharge_time (datetime | None): The date and time when the patient was discharged. None if still admitted.
        admission_type (AdmissionType): The type of admission (e.g., emergency, planned, urgent).
        admisison_location (Location): The location/department where the patient was admitted.
        discharge_location (Location): The location where the patient was discharged to.
        language (Language): The primary language spoken by the patient.
        religion (Religion): The religious affiliation of the patient.
        marital_status (MaritalStatus): The marital status of the patient.
        ethnicity (Ethnicity): The ethnic background of the patient.
    """

    subject: str
    hospital_admission: str
    admission_time: datetime
    death_time: datetime | None
    discharge_time: datetime | None
    admission_type: AdmissionType
    admisison_location: Location
    discharge_location: Location
    language: Language
    religion: Religion
    marital_status: MaritalStatus
    ethnicity: Ethnicity


class MedicalPathway(BaseModel):
    """
    Represents a medical pathway as a sequence of medical events that include diagnoses, treatmens, and labs.
    Events must happen in sequencial order by date.
    """

    step: list[AdmissionEvent | LabEvent | ProcedureEvent]
